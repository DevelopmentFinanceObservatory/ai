"""The minimal planner's run: a Pydantic AI run over the planner's Gemini model.

`run_minimal_planner` renders the brief (`planner.minimal.brief`), then calls the
model with the instruction and the three tools until a program compiles, the user
is asked, or the run gives up:

- `plan` parses the draft program (`planner.draft.Draft`), resolves through Search
  the years of each read no reading serves and that states none, lowers the program
  (`planner.draft.lower`), and runs production's proposal chain on it: admission,
  translation and compiling (`planner.tools.propose_and_translate`). Each call is a
  whole program: a first draft on a state holding no plan, or on an amendment a patch
  replacing the plan the user changed (`on_record`). A compiled program ends the run
  with no further model call. Otherwise the call answers every problem found at that
  stage at once, each as `{step, field, code, say, fix}`, at most `MAX_PROBLEMS`. A
  problem whose one fix is the step without the fields it may not state is applied by
  the server, which records it under `server_set`. A second `plan` call in one
  generation is refused unread. After `MAX_PLAN_CALLS` first calls that did not
  compile, the run ends on a typed refusal. A program of declines with no steps, which
  lowering takes only where they cover every ask, goes to admission as a plan stating
  no requirement; where admission finds every decline earned it answers `ProblemCode.NOTHING_TO_PLAN`, which ends the run refused on that
  answer, naming the declined asks. A translation whose referral closes the entry
  (`harness.planner_run.closing_refusal`: a failure repeated, an internal one, or one
  past a bound of the turn's budget) ends the run refused on that refusal. A
  proposal refused because Search left out a scope choice the read's words state
  (`translator.stated_drop`) shows the model no problem: the run puts the question
  to the user in code and ends asked, or, where a question this turn named the same
  drops, ends refused on them (`_Run._stated_drop`).
- `get_skill` reads a page through data-mcp (`planner.skills.read_skill_page`), and
  the run records which generation asked for it.
- `ask_user` takes one question and stores it as the planner's pending ask, in the
  shape the planner node pauses on (`planner.tools.ask_user`): its question as the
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
the draft's vocabulary (`planner.minimal.refusals`), naming the draft step a lowered
requirement came from.

Every generation is streamed, and its seconds and token counts are recorded. A
generation the turn's budget (`harness.turn_budget.current_turn_budget`) closes while
the run is going ends it refused, on the code of the bound that closed it. The budget
closes a generation only where the client's stream is kept to it
(`harness.gemini_wire.GeminiStream`), as the planner served in Studio is
(`harness.planner_adapter`).
"""

from __future__ import annotations

import copy
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from common.telemetry.tracing import current_trace_id
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from google.genai import Client, types
from pydantic import ConfigDict, ValidationError, create_model
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tool_manager import ToolManager

from harness import plan_display
from harness.agents.models.gemini_agent import declared_tool
from harness.agents.models.gemini_model import planner_model
from harness.agents.models.gemini_wire import StreamResumedError, added_usage, resumed_over_output
from harness.agents.models.settings import agent_thinking_config
from harness.agents.models.usage import log_usage
from harness.agents.planner import tools as planner_tools
from harness.agents.planner.call import Step
from harness.agents.planner.draft.lower import Lowered, lowered, shares_of_one_total
from harness.agents.planner.draft.lower_ops import year_of
from harness.agents.planner.draft.lower_reads import unpinned_read
from harness.agents.planner.draft.model import (
    PICK_OPS,
    Draft,
    DraftError,
    Op,
    Picked,
    Problem,
    Readings,
    note_step,
    picked_candidates,
    raw_steps,
    session_steps,
)
from harness.agents.planner.draft.model import Step as DraftStep
from harness.agents.planner.draft.program import store_program
from harness.agents.planner.entry_ends import closing_refusal, failed_tool_answer, referral_of
from harness.agents.planner.prompt.brief import Brief, render_brief
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME, declarations
from harness.agents.planner.prompt.instruction import INSTRUCTION
from harness.agents.planner.prompt.refusals import (
    admission_problems,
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
from harness.agents.planner.submit.chain import Proposal, refused_in_force
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.agents.planner.tools import PROPOSE_PLAN
from harness.agents.planner.translate.tool import Translate
from harness.graph.state import ORCHESTRATOR_BRIEF_KEY
from harness.pipeline.contracts import resolver_digest
from harness.pipeline.prices import PRICES_OPTIONS
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.skills import read_skill_page
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.discover_source import SEARCH
from harness.pipeline.translation.discovery.search import search_part as discovery_search_part
from harness.pipeline.translation.stated_drop import (
    asked_before,
    clear_stated_drop,
    load_stated_drop,
    note_asked,
)
from harness.plan.model.decisions import is_code_written
from harness.plan.model.plan import Plan, authored, load_plan, save_plan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.state.plan_slots import (
    DECISION_PICK_STATE_KEY,
    PICKS_WARNED_ONE_TOTAL_STATE_KEY,
    PICKS_WARNED_STATE_KEY,
    amendment_entry,
    clear_plan,
    load_asks,
    save_pin_sources,
    save_plan_rounds,
    windowed_origins,
)
from harness.sentences import StopCode
from harness.settings import ThinkingLevelName
from harness.tools.shared import ASK_USER_NAME, GET_SKILL_NAME, AskQuestion, get_skill_fields
from harness.turn_budget import TurnBudget, current_turn_budget
from harness.turn_records import named_spec_ids, newest_per_spec_id

logger = logging.getLogger(__name__)

# A spec id as text states it.
_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")
# The most `plan` calls one run makes before it refuses.
MAX_PLAN_CALLS = 3
# The most generations one run makes, skill reads included.
MAX_GENERATIONS = 6
# The most problems one `plan` answer lists, as admission caps a refusal's fields.
MAX_PROBLEMS = 10
# The outcome of a `plan` answer that lists problems.
PROBLEMS = "problems"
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
# Why a program that declines an ask the prior plan answered is not offered.
DECLINED_ANSWERED = "declined_answered_ask"
DECLINED_ANSWERED_TEXT = (
    "The changed plan could not answer every question the plan before it answered, "
    "so the plan before it stands."
)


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
    call in one generation. `asks` are the `ask_user` calls' arguments. `proposals` holds one entry per `plan` call: what it was sent to admission as,
    with admission's answer (its outcome, code and message, and the requirement
    kinds it sent); for a call answered before admission, that answer's outcome and
    first problem code (`_unadmitted`); `None` for a call cut off before it answered.
    `last_refusal` is the code the last `plan` call counted toward `MAX_PLAN_CALLS`
    was answered with, at whatever stage refused it (`_refusal_code`), `None` where it
    was refused on none; a second call in one generation never sets it.
    `problems` counts the codes every `plan` answer listed, and `answers` keeps
    each answer's problems whole, with their `say` and `fix`. `unknown_calls` names
    each call of a tool the planner does not declare, in order, each answered with
    an `unknown_tool` problem. `asked` is the question
    an accepted `ask_user` put to the user. `replanned` marks an amendment drafted
    from the prior plan's card steps, the vocabulary not stating its program.
    `new_question` holds the words a hand-back passes on, and `new_question_in`
    names their message, `amendment` or `answer`. `refusal` is the text a run that
    ended refused leaves the user. `summary` is the mapping a compiled run's `plan`
    call was answered under `summary` (`planner.tools.declare_ready`: the version,
    revision and warnings), as the planner node passes it on. `failed_tool` names the tool
    that raised, ending the run `refused` on `TOOL_FAILED`, and `tool_error` is what it
    raised. `picks_not_held` names the user's picks a draft could not hold, ending
    the run `refused` on `ProblemCode.USER_PICK_NOT_HELD`, by step id. `closing` is
    the refusal that ended the run `refused` on its own code, which ends the entry
    final (`harness.planner_adapter.PlannerAdapter._FINAL_CODES`): admission's answer
    to a program declining every ask (`ProblemCode.NOTHING_TO_PLAN`), or what a translation's referral ends the entry on
    (`harness.planner_run.closing_refusal`), such as a failure repeated.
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
    """The `planner.call.PlannerCall` one tool call of the run is served under.

    The session's history it reads is the steps the entry keeps in its state
    (`planner.draft.session_steps`): each combination refusal admission gave, each
    ask the user was put, and the user's answer to it."""

    state: dict[str, Any]
    call_id: str | None = None

    def steps(self) -> Sequence[Step]:
        return session_steps(self.state)

    def records_read(self) -> int:
        """The draft session's step count: a plan this call records is read at it
        (`planner.call.PLAN_READ_STATE_KEY`), on the clock its steps are numbered on
        (`planner.draft.session_steps`)."""
        return len(session_steps(self.state))


def takes_searched_years(step: DraftStep) -> bool:
    """Whether `step` is a read no reading serves whose years Search's window settles:
    one that leaves an end out, or states it as `latest` or `latest-N`."""
    fixed = all(end is not None and end.isdigit() for end in (step.from_, step.to))
    return step.op is Op.READ and step.spec is None and step.measure is not None and not fixed


def with_window(step: DraftStep, window: tuple[int, int]) -> DraftStep:
    """`step` with each end it leaves out taken from `window`, the years Search finds
    for it, and each it states as `latest` or `latest-N` counted back from the
    window's end."""

    def bound(text: str | None, default: int) -> str:
        if text is None:
            return str(default)
        year = year_of(text, latest=window[1])
        return text if year is None else str(year)

    return step.model_copy(
        update={"from_": bound(step.from_, window[0]), "to": bound(step.to, window[1])}
    )


def note_answer(
    state: dict[str, Any], text: str, *, reply: Mapping[str, Any] | None = None
) -> None:
    """Note the user's `text` as the answer to the last ask the session's steps hold:
    the option or candidate whose label or id it states, else their own words.
    `reply` is the answer as Studio sends it to the ask's one question
    (`harness.graph.state.resume_answers`, `q1`), noted as it stands where given."""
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
    """Write the entry's pin sources (`planner.plan.save_pin_sources`, `_pin_sources`).
    The rest of the entry's opening is `harness.planner_adapter.open_entry`'s."""
    save_pin_sources(state, _pin_sources(state, held))


def _pin_sources(state: dict[str, Any], held: HeldReadings | None = None) -> dict[str, Any]:
    """A pin source for each spec_id the newest reading of each spec id names, in the
    order the brief lists readings (`newest_per_spec_id`), less those a run refused
    that no later search lifted, by `harness.reading_pins.pin_sources`, the
    derivation the draft vocabulary's readings share
    (`planner.draft.Readings.from_state`). A pin of a reading the brief holds back
    (`planner.minimal.brief.listed_readings`) admits as one it lists does. `held` are
    the readings `state` holds (`harness.reading_pins.HeldReadings`), read from
    `state` when not given."""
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
    their age (`planner.minimal.brief.listed_readings`): each the plan being changed
    pins, a windowed copy also by the spec id it copies (`planner.plan.windowed_origins`);
    on an entry `resuming` on the user's answer, each candidate the ask it answers offered,
    the last the session's steps hold, which `note_answer` answers; and each candidate
    the user picked answering an earlier ask (`planner.draft.picked_candidates`); and
    each the orchestrator's brief names, as it names the user's choice of one."""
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
        | set(_SPEC_ID.findall(str(state.get(ORCHESTRATOR_BRIEF_KEY) or "")))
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
    after the orchestrator's hand-off (`harness.graph.planning.plan_start`), once the
    entry has opened it (`harness.planner_adapter.PlannerAdapter.__call__`: the
    round count, the amendment mark, the held pick, the earned declines, the first
    draft's clearing, and the context a discovery call reads).

    On an amendment, `change` is the user's words, `prior_plan` the plan they
    changed and `prior_program` that plan as a draft, when the draft vocabulary states
    it; the run drafts the whole program again, from the card's steps in words where
    `prior_program` is `None`. `answered` is the question an earlier run asked and the user's
    answer to it, for the run that resumes on it, and `reply` that answer as Studio sent
    it, where it did (`note_answer`). `problems` are the problems a repair entry is
    asked to fix, shown in the brief. The user's picks on the card travel on the steps
    of `prior_program` they belong to (`planner.draft.Step.picked`), and the server
    carries them to each draft by step id (`carried_picks`).

    `tools` serves `get_skill`, Search for a read no reading serves, and the source
    reads admission asks for; `translate` is production's translation
    (`translator.tool.build_translate`). `skill_descriptions` gives each skill's
    description by id, for the brief. `stated_scope` reads the provider scope the
    user's words state, which admission reads. `records`, when
    given, gets the run's record before its first generation, so a caller the run
    raises to, or whose time limit cancels it, still holds what it did.

    The run is a Pydantic AI run (`planner.pydantic_agent.run_planner`) on the
    planner's model (`planner.model.planner_model`): `client` is the google-genai
    client its calls go through, each kept to the turn's budget. `emit`, when
    given, takes each model response with parts as it arrives and the answers of
    its calls once they are in (`planner.pydantic_agent.PlannerResponse`,
    `PlannerAnswers`), for Studio's status lines. The run traces as Pydantic AI's instrumentation does, its spans carrying the
    messages with `content_on_spans`, and naming `conversation_id`.

    A new question hands back `change` only on an entry the user's own words opened
    (`planner.plan.amendment_entry`): a pick's change on the plan card is the server's
    sentence (`harness.planner_adapter.pick_change`).
    """
    referenced = _referenced_spec_ids(
        state,
        prior_plan=prior_plan,
        prior_program=prior_program,
        resuming=answered is not None,
    )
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
        handed_back=_handed_back(change if amendment_entry(state) else None, answered),
        prior_plan=prior_plan,
        prior_answered=_answered_asks(prior_plan),
        prior_program=prior_program,
        kind=_entry_kind(state),
        conversation_id=conversation_id,
    )
    if records is not None:
        records.append(run.record)
    await run.drive()
    return run.record


@dataclass(frozen=True)
class _PicksNotHeld:
    """The user's picks a draft cannot hold (`scope_picks_not_held`)."""

    picks: tuple[str, ...]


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
    ended: bool = False
    # Whether a generation that called no tool was answered with `NO_CALL_NUDGE`.
    nudged: bool = False
    # The plan the user's change amends as a draft, whose steps carry the user's picks.
    prior_program: Draft | None = None
    # Who opened the entry (`_entry_kind`), read once as the run starts.
    kind: EntryKind = "repair"
    conversation_id: str | None = None
    # The step ids of the last program `plan` was sent, to name a problem's step by.
    draft_ids: tuple[str, ...] = ()
    # The last program lowered, exactly as `lower` took it, which a compiled run
    # stores beside its plan (`harness.agents.planner.draft.model.store_program`).
    program: Draft | None = None
    # The picked steps the answers of the response being answered name as dropped,
    # by the state key of the reason (a step left out, a share of one total), warned
    # of once the model reads those answers (`warn`).
    warning: dict[str, set[str]] = field(default_factory=dict)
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
        admission last saw (`patched_whole`)."""
        if self.prior_plan is not None and ending in ("asked", "refused"):
            save_plan(self.state, self.prior_plan)
        self.ended = True
        self.record.ending = ending
        self.record.code = code
        self.record.plan = load_plan(self.state)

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
        model = planner_model(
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
            unknown=_unknown_tool,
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
        for key, steps in warning.items():
            self.state[key] = sorted({*_warned_steps(self.state, key), *steps})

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
        of the state the calls wrote, and whether they ended the run. The calls write the state itself, not the run's
        view of it, so the keys are read against the state as the calls found it. A
        call of a tool the planner does not declare is recorded (`unknown_calls`)."""
        self.record.unknown_calls.extend(
            answer.name or "" for answer in answers.answers if answer.name not in _DECLARED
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
        answered by `harness.planner_run.failed_tool_answer`."""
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
            return _unknown_tool(name, ())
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
        proposal = await self._proposal(args)
        self.record.lowering_s += time.perf_counter() - started
        if isinstance(proposal, _PicksNotHeld):
            # The user's pick, which the server keeps and this draft cannot hold: the
            # entry ends refused once, the plan they hold kept (`end`).
            logger.error("the draft holds no room for the user's picks %s", list(proposal.picks))
            self.record.picks_not_held = list(proposal.picks)
            self.end("refused", ProblemCode.USER_PICK_NOT_HELD.value)
            return {"outcome": "refused", "code": ProblemCode.USER_PICK_NOT_HELD.value}
        if not isinstance(proposal, Proposal):
            return self._answer(proposal)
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
            return self._answer(arguments)
        before = load_plan(self.state)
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
        self._proposed(arguments, answer)
        if answer.get("code") == ProblemCode.COMBINATION_UNASKED.value:
            # The refusal an ask about the sum is read against, as a served turn's
            # transcript holds its response (`harness.agents.planner.call.combination_picks`).
            note_step(self.state, Step(kind="response", name=PROPOSE_PLAN, body=answer))
        if (ending := self._ending(answer, call)) is not None:
            return ending
        outcome = answer.get("outcome")
        if "summary" in answer:
            self.record.translation = _mapping(answer.get("translation"))
            self.record.summary = _mapping(answer["summary"])
            self.end("compiled")
            if self.record.plan is not None and self.program is not None:
                # The next entry on this plan edits this program.
                store_program(self.state, self.record.plan, self.program)
            return {"outcome": Outcome.OK.value}
        if outcome != Outcome.OK.value:
            return self._answer(admission_problems(answer, arguments, self.draft_ids))
        translation = _mapping(answer.get("translation")) or {}
        self.record.translation = translation
        if (gate := _mapping(answer.get("submission"))) is not None:
            # The plan compiled, and the execution gate held it back.
            return self._answer(admission_problems(gate, arguments, self.draft_ids))
        return self._answer(
            translation_problems(translation, self.draft_ids)
            or admission_problems(answer, arguments, self.draft_ids)
        )

    def _ending(self, answer: Mapping[str, Any], call: DraftCall) -> dict[str, Any] | None:
        """How the run ends on a `plan` call's `answer` before any problem is listed:
        asked about a stated choice Search left out (`_stated_drop`), or refused on a
        refusal that ends the entry; `None` where the answer leaves the run going."""
        dropped = load_stated_drop(self.state)
        if dropped is not None and _stated_drop_refused(answer):
            return self._stated_drop(dropped, call)
        closing = (
            # Every ask declined, each decline earned: no other draft answers more.
            dict(answer)
            if answer.get("code") == ProblemCode.NOTHING_TO_PLAN.value
            # A repeated, internal or out-of-budget failure: the next translation
            # stops where this one did.
            else closing_refusal(referral_of(_mapping(answer.get("translation"))))
        )
        return self._closed(closing) if closing is not None else None

    def _stated_drop(self, refused: Mapping[str, Any], call: DraftCall) -> dict[str, Any]:
        """Put the question about the stated choices Search left out to the user, as
        `refused` holds it (`translator.stated_drop.note_stated_drop`), and end the run
        asked; or, where a question this turn already named the same drops, close the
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
        asks = load_asks(self.state)
        refs = [(_mapping(decline) or {}).get("ask_ref") for decline in proposal.declined]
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
            return _validation_problems(exc, args)
        self.draft_ids = tuple(step.id for step in draft.steps)
        draft, problems = await self._found_years(draft)
        return problems or self._lowered(draft)

    def _answer(self, problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """The answer listing `problems`, the first `MAX_PROBLEMS` of them; a dropped
        pick it lists is warned of once the model reads it (`warn`)."""
        answer = _problems(problems)
        self.record.problems.update(problem["code"] for problem in answer["problems"])
        self.record.answers.append(answer["problems"])
        for said in answer["problems"]:
            if said["code"] == "picked_step_dropped":
                # The one-total problem names the step's pick, the left-out one its id.
                key = (
                    PICKS_WARNED_ONE_TOTAL_STATE_KEY
                    if said["field"] == "picked"
                    else PICKS_WARNED_STATE_KEY
                )
                self.warning.setdefault(key, set()).add(str(said["step"]))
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
        if not isinstance(found, Lowered):
            return found
        self.program = lowered_from
        return found.proposal

    async def _found_years(self, draft: Draft) -> tuple[Draft, list[dict[str, Any]]]:
        """`draft` with the years of each read no reading serves and that leaves an
        end open taken from Search (`takes_searched_years`, `with_window`), or the
        problems where the read lowers to no dataset requirement (`bad_field`, as
        `search_part` refuses it) or Search finds none (`no_data_found`)."""
        steps: list[DraftStep] = []
        problems: list[dict[str, Any]] = []
        for step in draft.steps:
            if not takes_searched_years(step):
                steps.append(step)
                continue
            try:
                part = search_part(step)
            except ValidationError as exc:
                problems += _requirement_problems(exc, step.id)
                steps.append(step)
                continue
            window = await self._searched_window(part)
            if window is None:
                problems.append(
                    problem(
                        step.id,
                        "measure",
                        "no_data_found",
                        "Search finds no data for this read. Read a listed reading, "
                        "or decline the ask.",
                    )
                )
                steps.append(step)
                continue
            steps.append(with_window(step, window))
        return draft.model_copy(update={"steps": tuple(steps)}), problems

    async def _searched_window(self, part: Mapping[str, Any]) -> tuple[int, int] | None:
        """The years Search finds for `part`, `None` where it answers with none."""
        try:
            answer = await self.tools.call_tool(op=SEARCH, arguments={"parts": [part]})
        except ToolSurfaceUnavailableError:
            return None
        envelope = _mapping((answer.meta or {}).get(SEARCH_ENVELOPE_META_KEY))
        if answer.is_error or envelope is None:
            return None
        digest = resolver_digest(envelope)
        parts = digest.get("part_digests") or [digest]
        window = parts[0].get("window") if parts else None
        if not isinstance(window, Mapping):
            return None
        return int(window["start"]), int(window["end"])

    async def _get_skill(self, args: Mapping[str, Any], generation: int) -> dict[str, Any]:
        arguments = {key: value for key, value in args.items() if value is not None}
        try:
            stated = _GetSkillArguments.model_validate(arguments)
        except ValidationError as exc:
            return self._answer(_validation_problems(exc, arguments))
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
            return self._answer([dict(_SECOND_ASK)])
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
        answer = planner_tools.ask_user(
            call,
            lambda: self._asked(question.question),
            message=question.question,
            candidates=candidates,
            options=_fixed_options(labels),
            recommended_spec_id=None,
            rationale=None,
        )
        if self.ended:
            pending = self.state[planner_tools.PENDING_ASK_STATE_KEY]
            note_step(
                self.state, Step(kind="call", call_id=pending["call_id"], args=pending["args"])
            )
            return answer
        return self._answer([tool_problem(answer)])


def _stated_drop_refused(answer: Mapping[str, Any]) -> bool:
    """Whether a `plan` call's `answer` is the refusal of a search answer that left out
    a choice its words state: admission's (`submission.service._aligned_bases`) or
    translation's, a referral stopping on that code (`translator.discovery`)."""
    code = ProblemCode.STATED_CHOICE_NOT_APPLIED.value
    translation = _mapping(answer.get("translation")) or {}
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
    from it was earned when it was recorded (`submission.service._decline_unearned`)."""
    arguments = proposal_arguments(proposal)
    save_plan_rounds(state, 0)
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
    base = patched_whole(prior_plan)
    save_plan(state, base)
    return replacing(arguments, base)


def patched_whole(prior: Plan) -> Plan:
    """`prior` as the plan a whole program's patch amends, so the plan admitted states
    exactly the program's account of the asks. A patch's answers and its declines
    naming an ask replace whatever accounted for that ask before
    (`planner.plan.Plan.amend`), and the program accounts for every ask; a decline
    naming no ask stays for the plan's life, and no patch removes it, so `prior` is
    amended without them. The program states none, since every draft decline names
    its ask."""
    return prior.model_copy(
        update={"declined": tuple(d for d in prior.declined if d.ask_ref is not None)}
    )


def replacing(arguments: Mapping[str, Any], prior: Plan) -> dict[str, Any]:
    """`arguments`, a whole program's `propose_plan` arguments, as a patch of `prior`
    that leaves nothing of it: its version, and each requirement and decision of the
    plan as the model wrote it (`planner.plan.authored`) the program does not state,
    less the decisions admission writes itself (`planner.plan.is_code_written`).
    The patch keeps `prior`'s question, which admission holds fixed for the turn."""
    written = authored(prior)
    ids = {r["id"] for r in arguments.get("evidence_requirements") or ()}
    slots = {d["slot"] for d in arguments.get("decisions") or ()}
    return {
        **{name: value for name, value in arguments.items() if name != "question"},
        "amends_version": prior.version,
        "removed_evidence_requirements": [
            r.id for r in written.evidence_requirements if r.id not in ids
        ],
        # Admission writes the decisions it owns again on every proposal, so the
        # patch leaves them to it.
        "removed_decisions": [
            d.slot for d in written.decisions if d.slot not in slots and not is_code_written(d)
        ],
    }


def card_lines(plan: Plan) -> list[str]:
    """`plan`'s steps as its card words them (`harness.plan_display.card_rows`), one
    line each, label then description; an uncompiled plan's requirements in words."""
    if plan.translation is None or plan.workflow is None:
        return [str(row["sentence"]) for row in plan_display.requirement_rows(plan)]
    return [f"{row['label']}: {row['description']}" for row in plan_display.card_rows(plan)]


def _handed_back(
    change: str | None, answered: tuple[str, str] | None
) -> tuple[str, Literal["amendment", "answer"]] | None:
    """The words a new question hands back: the user's answer on a run that resumed
    on one, else the change; `None` with no change."""
    if change is None:
        return None
    if answered is not None:
        return answered[1], "answer"
    return change, "amendment"


def _answered_asks(plan: Plan | None) -> frozenset[str]:
    """The asks `plan` answered, by text."""
    if plan is None:
        return frozenset()
    return frozenset(plan.asks[a.ask] for a in plan.answered if a.ask < len(plan.asks))


def proposal_arguments(proposal: Proposal) -> dict[str, Any]:
    """`proposal` as `propose_plan` arguments, the fields at their default left out."""
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, default in _PROPOSAL_DEFAULTS.items()
        if (value := getattr(proposal, name)) != default
    }


_PROPOSAL_DEFAULTS = {name: getattr(Proposal(), name) for name in Proposal.__dataclass_fields__}


def search_part(step: DraftStep) -> dict[str, Any]:
    """The Search part for an unpinned read, with no time, so Search answers with the
    years its source holds.
    The part is built as translation builds it (`translator.discovery.search_part`)
    from the requirement the read lowers to (`planner.draft.unpinned_read`): parties
    with their roles (`party_role`), and only the sides of a flow as open roles
    (`requirement_open_roles`). A unit in constant prices with no base year goes
    without one.

    Raises:
        ValidationError: If the read lowers to no dataset requirement.
    """
    # The part sends no time, so the requirement's years are any year it validates.
    body = unpinned_read(step, (2000, 2000))
    unit = body.pop("unit", None)
    requirement = DatasetRequirement.model_validate(body)
    part = dict(discovery_search_part(requirement, requirement.measure))
    part.pop("time", None)
    if unit is not None:
        year = unit.get("base_year")
        prices = (
            f"{unit['prices']} {year}" if unit["prices"] == "constant" and year else unit["prices"]
        )
        part["unit"] = f"{prices} {unit['currency']}"
    return part


def _fixed_options(labels: Sequence[str]) -> list[dict[str, str]]:
    """The fixed options a refusal offers whose labels `labels` are, else the labels."""
    for fixed in (COMBINATION_OPTIONS, PRICES_OPTIONS):
        if sorted(labels) == sorted(option["label"] for option in fixed):
            return [dict(option) for option in fixed]
    return [{"label": label} for label in labels]


def lower_settling(
    draft: Draft, readings: Readings, *, kind: EntryKind = "repair"
) -> tuple[Lowered | list[dict[str, Any]], list[dict[str, str]], Draft]:
    """`draft` lowered (`planner.draft.lowered`) as a `plan` call lowers it, the fix of
    each problem the server settles alone applied first, or the problems left; each
    settled problem's step, field and code; and the draft lowered, with those fixes.
    On an amendment (`kind`), a pick the user's change leaves nothing to apply to
    (`picked_not_used`) is dropped as settled; on any other entry it is a problem."""
    settled_all: list[dict[str, str]] = []
    for _ in range(2):
        try:
            return lowered(draft, readings), settled_all, draft
        except DraftError as exc:
            settled = [p for p in exc.problems if _settled_alone(p, kind=kind)]
            if not settled or len(settled) < len(exc.problems):
                return [_from_draft(p) for p in exc.problems], settled_all, draft
            fixes = {p.step: DraftStep.model_validate(p.fix[0]) for p in settled}
            draft = draft.model_copy(
                update={"steps": tuple(fixes.get(s.id, s) for s in draft.steps)}
            )
            settled_all += [{"step": p.step, "field": p.field, "code": p.code} for p in settled]
    return lowered(draft, readings), settled_all, draft


def _settled_alone(problem: Problem, *, kind: EntryKind) -> bool:
    """Whether the server writes `problem`'s fix itself: the one legal value is the
    step without the fields it may not state, or, on an amendment, without a pick the
    user's change left nothing to apply to."""
    codes = {"field_not_taken", "picked_not_used"} if kind == "amendment" else {"field_not_taken"}
    return (
        problem.code in codes and len(problem.fix) == 1 and problem.fix[0].get("id") == problem.step
    )


# Who opened the planner's entry, which decides how a redraft may treat a pick:
# the user's words, a repair of a refused plan, or the replan of a prices pick.
EntryKind = Literal["amendment", "repair", "pick"]
# The fields of a pick (`harness.agents.planner.draft.model.Picked`).
_PICK_FIELDS = ("n", "years", "scope")


def _entry_kind(state: Mapping[str, Any]) -> EntryKind:
    """Who opened the planner's current entry, read off the marks the entry opened
    with: the user's words (`planner.plan.amendment_entry`), a pick on the card
    (`DECISION_PICK_STATE_KEY`, which only a prices pick leaves to the planner), or
    neither, a repair."""
    if amendment_entry(cast(Any, state)):
        return "amendment"
    if state.get(DECISION_PICK_STATE_KEY) is not None:
        return "pick"
    return "repair"


def lowered_draft(
    draft: Draft,
    state: dict[str, Any],
    *,
    prior_program: Draft | None,
    kind: EntryKind,
    prior_plan: Plan | None = None,
) -> tuple[Lowered | list[dict[str, Any]], list[dict[str, Any]], Draft]:
    """What a `plan` call's `draft` lowers to on `state`, or its problems; the fields
    the server set; and the draft as lowering took it, which a compiled plan stores:
    the user's picks on `prior_program` carried by step id (`carried_picks`, over the
    steps the entry has warned of, by reason, `_warned_steps`), then lowering with the
    fixes the
    server settles alone (`lower_settling`), reading the user's prices against
    `prior_plan`, the plan admission reads the draft against (`on_record`), on every
    reading in the conversation (`planner.draft.Readings.from_state`), whatever the
    brief lists."""
    warned = frozenset(_warned_steps(state, PICKS_WARNED_STATE_KEY))
    readings = Readings.from_state(state, plan=prior_plan)
    # The user's words may make a picked share a share of one total, which drops the pick.
    one_total = shares_of_one_total(draft, readings) if kind == "amendment" else frozenset()
    draft, problems, restored = carried_picks(
        draft,
        prior_program,
        kind=kind,
        warned=warned,
        one_total=one_total,
        warned_one_total=frozenset(_warned_steps(state, PICKS_WARNED_ONE_TOTAL_STATE_KEY)),
    )
    server_set = [
        {"step": step_id, "field": "picked", "code": "pick_restored"} for step_id in restored
    ]
    if problems:
        return [_from_draft(p) for p in problems], server_set, draft
    found, settled, draft = lower_settling(draft, readings, kind=kind)
    return found, server_set + settled, draft


def _warned_steps(state: Mapping[str, Any], key: str) -> list[str]:
    """The ids of the picked steps a dropped-pick problem (`picked_step_dropped`) has
    named to the model on the entry for the reason `key` holds: left out
    (`PICKS_WARNED_STATE_KEY`) or made a share of one total
    (`PICKS_WARNED_ONE_TOTAL_STATE_KEY`) (`_Run.warn`)."""
    return [str(step_id) for step_id in state.get(key) or ()]


def carried_picks(
    draft: Draft,
    prior: Draft | None,
    *,
    kind: EntryKind,
    warned: Collection[str],
    one_total: Collection[str] = (),
    warned_one_total: Collection[str] = (),
) -> tuple[Draft, list[Problem], list[str]]:
    """`draft` with the user's picks on `prior`, the program it redrafts, carried by
    step id (`planner.draft.Step.picked`); the problems it draws; and the ids of the
    steps whose pick the server put back. `kind` is who opened the entry.

    A step of `prior` holding a pick keeps it in `draft` where a step of the same id and
    an op that takes the pick (`planner.draft.PICK_OPS`) is there; a pick the step
    leaves out is put back, and a count equal to the picked one restates it. Only the
    user's words, on an amendment, change a pick: a count the step states wins over
    the picked one, and so does another picked value. On a repair or a pick's replan
    either is a problem. A pick on a step `prior` gave none is a problem on any entry.

    A picked step `draft` leaves out, or gives an op that cannot take the pick, is a
    problem naming the pick: on a repair or a pick's replan each time, since nothing
    the user said removes it, and on an amendment until the model has read it once
    (`warned` holds the ids it has read named), so a draft that leaves it out again is
    taken as the change removing it. A share an amendment's draft makes a share of
    one total (`one_total`, `planner.draft.shares_of_one_total`), which holds no
    picked share denominator, is named the same way: a problem naming the pick until
    the model has read that problem (`warned_one_total`; a warning for the step left
    out is no warning about one total, nor the reverse), then the change asking for
    one total, which drops the
    pick from what the step holds and what it states. On any other entry the run
    refuses such a draft first (`scope_picks_not_held`).
    """
    held = {
        step.id: (step.picked, step.op)
        for step in (prior.steps if prior is not None else ())
        if step.picked is not None
    }
    words = kind == "amendment"
    problems: list[Problem] = []
    restored: list[str] = []
    steps: list[DraftStep] = []
    kept_ids: set[str] = set()
    for drafted in draft.steps:
        step = drafted
        own = held.get(step.id, (None, None))[0]
        if words and own is not None and own.scope is not None and step.id in one_total:
            kept_ids.add(step.id)
            if step.id not in warned_one_total:
                problems.append(
                    Problem(
                        step.id,
                        "picked",
                        "picked_step_dropped",
                        f"step {step.id} held the user's pick of {_chose(own)}, which the "
                        "user picked on the card and a share of one total cannot hold; keep "
                        "it a share of each member, or send this share again if the "
                        "change asks for one total",
                    )
                )
                steps.append(step)
                continue
            # Named once and sent again: the change asks for the one total.
            own = _without_scope(own)
            step = step.model_copy(update={"picked": _without_scope(step.picked)})
        if own is not None and not _takes(step.op, own):
            own = None
        stated = step.picked or Picked()
        for name in _PICK_FIELDS:
            value = getattr(stated, name)
            if value is None or value == getattr(own, name, None):
                continue
            if own is not None and getattr(own, name) is not None and words:
                continue
            problems.append(_pick_problem(step.id, own, name))
        if own is None:
            steps.append(step)
            continue
        kept_ids.add(step.id)
        echoed = step.n is not None and step.n == own.n
        if step.n is not None and own.n is not None and not echoed and not words:
            problems.append(_pick_problem(step.id, own, "n"))
        carried = Picked(
            **{
                name: getattr(stated, name)
                if words and getattr(stated, name) is not None
                else getattr(own, name)
                for name in _PICK_FIELDS
            }
        )
        if step.n is not None and not echoed:
            carried = carried.model_copy(update={"n": None})
        kept = carried if any(getattr(carried, name) is not None for name in _PICK_FIELDS) else None
        if kept is not None and step.picked != kept:
            restored.append(step.id)
        steps.append(step.model_copy(update={"picked": kept, "n": None if echoed else step.n}))
    for step_id, (own, _) in held.items():
        if step_id in kept_ids or (words and step_id in warned):
            continue
        problems.append(
            Problem(
                step_id,
                "id",
                "picked_step_dropped",
                f"step {step_id} held the user's pick of {_chose(own)}; keep its id and op"
                + (", or leave it out if the change removes it" if words else ""),
            )
        )
    return draft.model_copy(update={"steps": tuple(steps)}), problems, restored


def _without_scope(picked: Picked | None) -> Picked | None:
    """`picked` without its share denominator, `None` where nothing else is left."""
    if picked is None:
        return None
    kept = picked.model_copy(update={"scope": None})
    return kept if kept != Picked() else None


def scope_picks_not_held(draft: Draft, prior: Draft | None, readings: Readings) -> list[str]:
    """The ids of the steps of `prior` holding a picked share denominator that `draft`
    makes a share of one total, which holds no such pick
    (`planner.draft.shares_of_one_total`). Nothing the server writes keeps it, and it
    is the user's, so a run their words did not open ends refused
    (`ProblemCode.USER_PICK_NOT_HELD`)."""
    held = [
        step.id
        for step in (prior.steps if prior is not None else ())
        if step.picked is not None and step.picked.scope is not None
    ]
    if not held:
        return []
    one_total = shares_of_one_total(draft, readings)
    return [step_id for step_id in held if step_id in one_total]


def _takes(op: Op, picked: Picked) -> bool:
    """Whether a step doing `op` takes every field of `picked`."""
    return all(getattr(picked, name) is None or op in PICK_OPS[name] for name in _PICK_FIELDS)


def _chose(picked: Picked) -> str:
    """The user's pick in words, for a problem naming it."""
    if picked.n is not None:
        return str(picked.n)
    if picked.years is not None:
        return f"the {picked.years} of the years"
    return f"{picked.scope} shares"


def _pick_problem(step_id: str, own: Picked | None, name: str) -> Problem:
    """The problem with a step stating a pick other than the one it holds, `own`."""
    if own is None or getattr(own, name) is None:
        say = (
            "picked is the server's record of the user's choices; leave it out of a step "
            "it did not send it on"
        )
    else:
        say = (
            f"the user picked {_chose(own)} on this step; leave picked as the server sent "
            "it and n out"
        )
    return Problem(step_id, "picked" if name != "n" else "n", "picked_not_held", say)


# The answer to an `ask_user` call after another in its response.
_SECOND_ASK = problem(
    "",
    "",
    "one_ask_a_turn",
    f"This response calls {ASK_USER_NAME} more than once, and the user answers one "
    "question at a time. Ask this one in your next response, if it still needs asking.",
)

# The tools the planner declares.
_DECLARED = frozenset({PLAN_NAME, GET_SKILL_NAME, ASK_USER_NAME})


def _unknown_tool(name: str, tools: Sequence[str]) -> dict[str, Any]:
    """The answer to a call of `name`, a tool the planner does not declare."""
    del tools
    return _problems([problem("", "", "unknown_tool", f"No tool {name}.")])


def _problems(problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"outcome": PROBLEMS, "problems": list(problems[:MAX_PROBLEMS])}


def _from_draft(found: Problem) -> dict[str, Any]:
    return problem(found.step, found.field, found.code, found.say, [dict(f) for f in found.fix])


# `get_skill`'s arguments as data-mcp takes them, so a call it would refuse, such as one
# whose `offset` is no whole number or that names an argument it has none of, is a
# `bad_field` problem, and data-mcp reads the arguments as validated.
_GetSkillArguments = create_model(
    "GetSkillArguments",
    __config__=ConfigDict(extra="forbid"),
    **cast(Any, get_skill_fields()),
)


def _requirement_problems(exc: ValidationError, step_id: str) -> list[dict[str, Any]]:
    """Why the read `step_id` lowers to no dataset requirement, a `bad_field` problem
    on the field each error names."""
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        names = [str(element) for element in error["loc"] if isinstance(element, str)]
        problems.append(problem(step_id, names[-1] if names else "", "bad_field", error["msg"]))
    return problems


def _validation_problems(exc: ValidationError, args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A `bad_field` problem for each error, on the step it names: by its id, else by
    its place in the list the call sent it in, `reads[i]` or `steps[i]`. A draft holds
    the reads first (`planner.draft.raw_steps`), so its index past them is a step's."""
    steps = raw_steps(args) or []
    reads = args.get("reads")
    sent = len(reads) if isinstance(reads, list | tuple) else 0
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        loc = error["loc"]
        step = ""
        if len(loc) > 1 and loc[0] == "steps" and isinstance(loc[1], int) and loc[1] < len(steps):
            index, raw = loc[1], steps[loc[1]]
            place = f"reads[{index}]" if index < sent else f"steps[{index - sent}]"
            step = str(raw.get("id") or place) if isinstance(raw, Mapping) else place
        names = [str(element) for element in loc if isinstance(element, str)]
        problems.append(problem(step, names[-1] if names else "", "bad_field", error["msg"]))
    return problems


def _mapping(value: object) -> dict[str, Any] | None:
    return {str(key): item for key, item in value.items()} if isinstance(value, Mapping) else None


__all__ = [
    "DECLINED_ANSWERED",
    "DECLINED_ANSWERED_TEXT",
    "MAX_GENERATIONS",
    "MAX_PLAN_CALLS",
    "MAX_PROBLEMS",
    "NO_CALL_NUDGE",
    "PLAN_CALLS_SPENT",
    "DraftCall",
    "EntryKind",
    "Generation",
    "MinimalRun",
    "SkillRead",
    "card_lines",
    "carried_picks",
    "lowered_draft",
    "on_record",
    "patched_whole",
    "proposal_arguments",
    "run_minimal_planner",
    "search_part",
]
