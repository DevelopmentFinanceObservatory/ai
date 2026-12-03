"""The minimal planner's run, over google-genai with no agent framework.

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
  compile, the run ends on a typed refusal.
- `get_skill` reads a page through data-mcp (`planner.skills.read_skill_page`), and
  the run records which generation asked for it.
- `ask_user` takes one question and stores it as the planner's pending ask, in the
  shape the planner node pauses on (`planner.tools.ask_user`): its question as the
  message, an option naming a spec_id as a candidate, any other option by label.
  An accepted ask ends the run.

On an amendment the run drafts the whole program again, from the prior program as a
draft, or, where the draft vocabulary cannot state it, from the prior plan's card
steps in words (`replanned`). A `plan` call with `new_question` and no steps ends the
run as a hand-back: nothing is recorded, and the run names the words to hand on, the
user's answer on a run that resumed on one, else the change. A program that declines
an ask the prior plan answered is not offered: the run ends refused, and the prior
plan stays the one pending.

A generation that calls no tool is answered once with `NO_CALL_NUDGE`; a second
ends the run refused, `no_call`. Admission's and translation's refusals are said in
the draft's vocabulary (`planner.minimal.refusals`), naming the draft step a lowered
requirement came from.

Every generation is streamed, and its seconds and token counts are recorded.
"""

from __future__ import annotations

import copy
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from compiler.surface import ToolSurface, ToolSurfaceUnavailableError
from data_mcp.search_result import SEARCH_ENVELOPE_META_KEY
from google.genai import Client, types
from harness import plan_display
from harness.graph.state import conversation_readings
from harness.planner_adapter import pin_sources
from harness.settings import ThinkingLevelName
from harness.shared_tools import ASK_USER_NAME, GET_SKILL_NAME, AskQuestion, get_skill_fields
from harness.tool_contracts import resolver_digest
from harness.turn_records import SearchReading, named_spec_ids, newest_per_spec_id
from pydantic import ConfigDict, ValidationError, create_model
from submission.prices_choice import PRICES_OPTIONS
from submission.service import COMBINATION_OPTIONS, Proposal, refused_in_force
from translator.discovery import SEARCH, resolving_once
from translator.discovery import search_part as discovery_search_part
from translator.mechanical import clear_compile_failures
from translator.tool import Translate

from planner import tools as planner_tools
from planner.call import ResponseCall, Step
from planner.draft import (
    SESSION_STEPS_KEY,
    Draft,
    DraftError,
    Op,
    Problem,
    Readings,
    lower,
    note_step,
    session_steps,
    unpinned_read,
    year_of,
)
from planner.draft import Step as DraftStep
from planner.minimal.brief import Brief, render_brief
from planner.minimal.declaration import PLAN_NAME, declarations
from planner.minimal.instruction import INSTRUCTION
from planner.minimal.refusals import (
    admission_problems,
    problem,
    tool_problem,
    translation_problems,
)
from planner.plan import (
    DatasetRequirement,
    Plan,
    UnsupportedOperation,
    authored,
    clear_plan,
    clear_unsupported,
    load_asks,
    load_plan,
    record_optional_decline,
    save_amendment_entry,
    save_answered_in_words,
    save_decision_pick,
    save_pin_sources,
    save_plan,
    save_plan_rounds,
    save_refused_specs,
)
from planner.skills import SKILLS_READ_STATE_KEY, read_skill_page
from planner.specs import PROPOSE_PLAN
from planner.stated_scope import StatedScopeReader
from planner.tool_results import Outcome, ProblemCode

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
NO_CALL_NUDGE = "Call plan, or decline the ask."

# How a run ended: a compiled program, a question for the user, a new question
# handed back, or a refusal.
type Ending = Literal["compiled", "asked", "new_question", "refused"]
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
    call in one generation. `resumes` holds the run's resume on the user's answer, when
    it resumed on one: the session steps the entry held before it (`steps`), the
    answer (`answer`), and the index in `drafts` its drafts start at (`from_draft`).
    `proposals` holds one entry per `plan` call: what it was sent to admission as,
    with admission's answer (its outcome, code and message, and the requirement
    kinds it sent); for a call answered before admission, that answer's outcome and
    first problem code (`_unadmitted`); `None` for a call cut off before it answered.
    `problems` counts the codes every `plan` answer listed, and `answers` keeps
    each answer's problems whole, with their `say` and `fix`. `asked` is the question
    an accepted `ask_user` put to the user. `replanned` marks an amendment drafted
    from the prior plan's card steps, the vocabulary not stating its program.
    `new_question` holds the words a hand-back passes on, and `new_question_in`
    names their message, `amendment` or `answer`. `refusal` is the text a run that
    ended refused leaves the user.
    """

    brief: Brief
    ending: Ending = "refused"
    code: str | None = None
    plan: Plan | None = None
    translation: Mapping[str, Any] | None = None
    generations: list[Generation] = field(default_factory=list)
    skill_reads: list[SkillRead] = field(default_factory=list)
    drafts: list[Mapping[str, Any]] = field(default_factory=list)
    second_plans: list[int] = field(default_factory=list)
    resumes: list[dict[str, Any]] = field(default_factory=list)
    proposals: list[dict[str, Any] | None] = field(default_factory=list)
    problems: Counter[str] = field(default_factory=Counter)
    answers: list[list[dict[str, Any]]] = field(default_factory=list)
    server_set: list[dict[str, str]] = field(default_factory=list)
    lowering_s: float = 0.0
    asked: str | None = None
    replanned: bool = False
    new_question: str | None = None
    new_question_in: Literal["amendment", "answer"] | None = None
    refusal: str | None = None


@dataclass
class DraftCall:
    """The `planner.call.PlannerCall` one tool call of the run is served under.

    The session's history it reads is the steps the entry keeps in its state
    (`planner.draft.session_steps`): each combination refusal admission gave, each
    ask the user was put, and the user's answer to it."""

    state: dict[str, Any]
    call_id: str | None = None
    calls: tuple[ResponseCall, ...] = ()

    def steps(self) -> Sequence[Step]:
        return session_steps(self.state)

    def response_calls(self) -> Sequence[ResponseCall]:
        return self.calls

    def records_read(self) -> int:
        return 0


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


def note_answer(state: dict[str, Any], text: str) -> None:
    """Note the user's `text` as the answer to the last ask the session's steps hold:
    the option or candidate whose label or id it states, as Studio sends a pick, else
    their own words."""
    asked = next((step for step in reversed(session_steps(state)) if step.kind == "call"), None)
    if asked is None:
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


def open_first_draft(state: dict[str, Any], *, amending: bool = False) -> None:
    """Ready `state` for a first draft, as the served planner opens one: no plan,
    rounds, pick, refused specs, skill reads or unsupported answers on record, and a
    pin source for each spec_id the readings name, less those a run refused.
    `amending` marks an entry the user's change to a plan opened, which drafts the
    whole program again."""
    save_plan_rounds(state, 0)
    save_amendment_entry(state, amending)
    save_decision_pick(state, None)
    clear_unsupported(state)
    clear_compile_failures(state)
    clear_plan(state)
    save_refused_specs(state, ())
    state[SKILLS_READ_STATE_KEY] = []
    record_optional_decline(state, UnsupportedOperation.NO_OPERATION_COVERS, terminal=True)
    save_answered_in_words(state, False)
    save_pin_sources(state, _pin_sources(state))


def _pin_sources(state: dict[str, Any]) -> dict[str, Any]:
    """A pin source for each spec_id the readings name, less those a run refused, by
    the served planner's own derivation (`harness.planner_adapter.pin_sources`), so a
    pin admits here as it does there."""
    readings = conversation_readings(state)
    shown = list(
        dict.fromkeys(
            spec_id
            for reading in newest_per_spec_id([SearchReading.model_validate(r) for r in readings])
            for spec_id in named_spec_ids(reading)
        )
    )
    return pin_sources(state, readings, shown, excluded=refused_in_force(state, readings))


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
    records: list[MinimalRun] | None = None,
) -> MinimalRun:
    """Draft a plan for the question `state` holds, a planner entry's session state
    after the orchestrator's hand-off (`harness.graph.planning.plan_start`).

    On an amendment, `change` is the user's words, `prior_plan` the plan they
    changed and `prior_program` that plan as a draft, when the draft vocabulary states
    it; the run drafts the whole program again, from the card's steps in words where
    `prior_program` is `None`. `answered` is the question an earlier run asked and the user's
    answer to it, for the run that resumes on it.

    `tools` serves `get_skill`, Search for a read no reading serves, and the source
    reads admission asks for; `translate` is production's translation
    (`translator.tool.build_translate`). `skill_descriptions` gives each skill's
    description by id, for the brief. `stated_scope` reads the provider scope the
    user's words state, as the served planner's `propose_plan` does. `records`, when
    given, gets the run's record before its first generation, so a caller the run
    raises to, or whose time limit cancels it, still holds what it did.
    """
    open_first_draft(state, amending=change is not None)
    resumes: list[dict[str, Any]] = []
    if answered is not None:
        resumes.append(
            {
                "from_draft": 0,
                "steps": copy.deepcopy(list(state.get(SESSION_STEPS_KEY) or ())),
                "answer": answered[1],
            }
        )
        note_answer(state, answered[1])
    replanned = prior_plan is not None and prior_program is None
    brief = render_brief(
        state,
        skill_descriptions=skill_descriptions,
        prior_program=prior_program,
        prior_lines=card_lines(prior_plan) if replanned and prior_plan is not None else (),
        change=change,
        answered=answered,
    )
    run = _Run(
        state=state,
        client=client,
        model=model,
        thinking_level=thinking_level,
        tools=tools,
        translate=translate,
        stated_scope=stated_scope,
        record=MinimalRun(brief=brief, replanned=replanned, resumes=resumes),
        handed_back=_handed_back(change, answered),
        prior_plan=prior_plan,
        prior_answered=_answered_asks(prior_plan),
    )
    if records is not None:
        records.append(run.record)
    with resolving_once(state):
        await run.drive()
    return run.record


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
    # The step ids of the last program `plan` was sent, to name a problem's step by.
    draft_ids: tuple[str, ...] = ()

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
        config = types.GenerateContentConfig(
            system_instruction=INSTRUCTION,
            tools=[types.Tool(function_declarations=declarations())],
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(self.thinking_level)
            ),
        )
        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=self.record.brief.text)])
        ]
        while not self.ended:
            if len(self.record.generations) >= MAX_GENERATIONS:
                self.end("refused", "generations_spent")
                return
            content = await self._generate(contents, config)
            contents.append(content)
            calls = [part.function_call for part in content.parts or () if part.function_call]
            if not calls and not self.nudged:
                # A reply in words ends nothing the first time: the model is told
                # once what the turn takes.
                self.nudged = True
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=NO_CALL_NUDGE)])
                )
                continue
            if not calls:
                self.end("refused", "no_call")
                return
            number = len(self.record.generations)
            named = tuple(
                ResponseCall(call.name or "", call.id or f"g{number}c{index}")
                for index, call in enumerate(calls)
            )
            answers: list[types.Part] = []
            planned = False
            for call, (name, call_id) in zip(calls, named, strict=True):
                args = dict(call.args or {})
                serving = DraftCall(self.state, call_id, named)
                if name == PLAN_NAME and planned:
                    answer = self._second_plan(args)
                elif name == PLAN_NAME:
                    planned = True
                    answer = await self._plan(args, serving)
                elif name == GET_SKILL_NAME:
                    answer = await self._get_skill(args, serving, number)
                elif name == ASK_USER_NAME:
                    answer = self._ask_user(args, serving)
                else:
                    answer = _problems([problem("", "", "unknown_tool", f"No tool {name}.")])
                answers.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=name, response=answer
                        )
                    )
                )
                if self.ended:
                    return
            if planned and len(self.record.drafts) - len(self.record.second_plans) >= (
                MAX_PLAN_CALLS
            ):
                self.end("refused", "plan_not_compiled")
                return
            contents.append(types.Content(role="user", parts=answers))

    async def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.Content:
        started = time.perf_counter()
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model, contents=contents, config=config
        )
        parts: list[types.Part] = []
        usage: types.GenerateContentResponseUsageMetadata | None = None
        async for chunk in stream:
            usage = chunk.usage_metadata or usage
            for candidate in chunk.candidates or ():
                if candidate.content is not None:
                    parts.extend(
                        part
                        for part in candidate.content.parts or ()
                        if not (part.thought and part.function_call is None)
                    )
        self.record.generations.append(
            Generation(
                number=len(self.record.generations) + 1,
                seconds=round(time.perf_counter() - started, 3),
                prompt_tokens=usage.prompt_token_count if usage else None,
                cached_tokens=usage.cached_content_token_count if usage else None,
                output_tokens=usage.candidates_token_count if usage else None,
                thinking_tokens=usage.thoughts_token_count if usage else None,
                called=tuple(p.function_call.name or "" for p in parts if p.function_call),
            )
        )
        return types.Content(role="model", parts=parts)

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
            # transcript holds its response (`planner.call.combination_picks`).
            note_step(self.state, Step(kind="response", name=PROPOSE_PLAN, body=answer))
        outcome = answer.get("outcome")
        if "summary" in answer:
            self.record.translation = _mapping(answer.get("translation"))
            self.end("compiled")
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
        if args.get("steps"):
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

    async def _proposal(self, args: Mapping[str, Any]) -> Proposal | list[dict[str, Any]]:
        """The proposal `args`, a `plan` call's arguments, lower to, or its problems."""
        try:
            draft = Draft.model_validate(args)
        except ValidationError as exc:
            return _validation_problems(exc, args)
        self.draft_ids = tuple(step.id for step in draft.steps)
        draft, problems = await self._found_years(draft)
        return problems or self._lowered(draft)

    def _answer(self, problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
        answer = _problems(problems)
        self.record.problems.update(problem["code"] for problem in answer["problems"])
        self.record.answers.append(answer["problems"])
        return answer

    def _lowered(self, draft: Draft) -> Proposal | list[dict[str, Any]]:
        lowered, settled = lower_settling(draft, Readings.from_state(self.state))
        self.record.server_set += settled
        return lowered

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
            answer = await self.tools.call_tool(tool=SEARCH, arguments={"parts": [part]})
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

    async def _get_skill(
        self, args: Mapping[str, Any], call: DraftCall, generation: int
    ) -> dict[str, Any]:
        arguments = {key: value for key, value in args.items() if value is not None}
        try:
            stated = _GetSkillArguments.model_validate(arguments)
        except ValidationError as exc:
            return self._answer(_validation_problems(exc, arguments))
        page = await read_skill_page(self.tools, stated.model_dump(exclude_none=True), call=call)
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
    plan as the model wrote it (`planner.plan.authored`) the program does not state.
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
        "removed_decisions": [d.slot for d in written.decisions if d.slot not in slots],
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
    draft: Draft, readings: Readings
) -> tuple[Proposal | list[dict[str, Any]], list[dict[str, str]]]:
    """`draft` lowered (`planner.draft.lower`) as a `plan` call lowers it, the fix of
    each problem the server settles alone applied first, or the problems left; and
    each settled problem's step, field and code."""
    settled_all: list[dict[str, str]] = []
    for _ in range(2):
        try:
            return lower(draft, readings), settled_all
        except DraftError as exc:
            settled = [p for p in exc.problems if _settled_alone(p)]
            if not settled or len(settled) < len(exc.problems):
                return [_from_draft(p) for p in exc.problems], settled_all
            fixes = {p.step: DraftStep.model_validate(p.fix[0]) for p in settled}
            draft = draft.model_copy(
                update={"steps": tuple(fixes.get(s.id, s) for s in draft.steps)}
            )
            settled_all += [{"step": p.step, "field": p.field, "code": p.code} for p in settled]
    return lower(draft, readings), settled_all


def _settled_alone(problem: Problem) -> bool:
    """Whether the server writes `problem`'s fix itself: the one legal value is the
    step without the fields it may not state."""
    return (
        problem.code == "field_not_taken"
        and len(problem.fix) == 1
        and problem.fix[0].get("id") == problem.step
    )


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
    raw_steps = args.get("steps")
    steps: list[Any] = raw_steps if isinstance(raw_steps, list) else []
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        loc = error["loc"]
        step = ""
        if len(loc) > 1 and loc[0] == "steps" and isinstance(loc[1], int) and loc[1] < len(steps):
            raw = steps[loc[1]]
            step = str(raw.get("id") or f"steps[{loc[1]}]") if isinstance(raw, Mapping) else ""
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
    "DraftCall",
    "Generation",
    "MinimalRun",
    "SkillRead",
    "card_lines",
    "lower_settling",
    "on_record",
    "open_first_draft",
    "patched_whole",
    "proposal_arguments",
    "run_minimal_planner",
    "search_part",
    "takes_searched_years",
    "with_window",
]
