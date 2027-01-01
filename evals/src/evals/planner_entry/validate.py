"""Check every task with no model call: its plans hold, and the set covers what it must.

Each task's reference plan, and each alternative, is proposed through the served
planner's own plan pipeline (`accepted_run`): the recording replays, the
orchestrator's tools take the searches and the hand-off, the served planner opens its
entry on that state with a scripted model that drafts nothing
(`minimal_entry.served_run`), and the payload goes to `propose_plan`'s admission
(`harness.agents.planner.tools.propose_and_translate`), the function the planner's `plan` tool hands
each lowered draft to, and again as that tool lowers the draft each payload projects to
(`drafted`), which can name a party by its reading's label. Each accepted plan then goes
through production's translation
(`harness.agents.planner.translate.tool.build_translate`) as admission runs it: each dataset
requirement's source found by `discover_source` (its pin's block, the windowed copy, a pin set
aside, a fresh search), entity names resolved, and the workflow compiled against the
real tool schemas. Its calls are answered only from what the recording holds under
the exact arguments they send now, so a payload whose translation asks anything
else, or that does not compile, fails; the newest-year read of a rolling step is
left out, since it reads the data. A task with `first_proposal_refusal` has to be
refused with that code first, then be accepted once the user, asked, picks adding
them. The reference plan, once accepted, has to do with its years what the task's
`period_reduction` says (`none` or `across_years`; `propose_plan` accepts no plan
that reads `unstated`), and an alternative what its own says when it states one. The
kinds a task's plans use together have to be exactly its `acceptable_kinds`, and
each has to use every one of its `required_kinds`. `unit_asked` has to agree with
whether the question or brief names a currency or price basis (`UNIT_WORDS`). An
amendment asking a new question has to end, in the served planner scripted to ask
first where the task scripts an answer, handing back the words of the message the
planner takes (`check_amendment`).

The set has to hold at least `MINIMUM_TASKS` tasks, a task requiring each kind, and,
filed under each kind, a task naming a neighbour: the kind it is most easily mistaken
for, which no correct plan for it uses. Each case folder under `cases/` is named for
the task or amendment it holds and filed under the task's kind, and holds only the
files of the layout `recordings.CASES_DIR` describes (`layout_faults`).

    just eval-planner-entry-validate
    just eval-planner-entry-validate --only share-health-oda-kenya
    just eval-planner-entry-validate --show share-health-oda-kenya   # the planner's brief
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import re
import sys
import traceback
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from google.genai import Client, types
from harness.agents.host.answers import store_searched_pin_readings
from harness.agents.planner import tools as planner_tools
from harness.agents.planner.call import PlannerCall
from harness.agents.planner.call import Step as SessionStep
from harness.agents.planner.carried import proposal_arguments
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import (
    DraftError,
    InexpressibleError,
    Readings,
    note_step,
)
from harness.agents.planner.draft.project import project
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.agents.planner.run import DraftCall, note_answer
from harness.agents.planner.submit.chain import PROPOSE_PLAN, Proposal
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS, COMBINE_OPTION
from harness.agents.planner.translate.tool import build_translate
from harness.cards.units.offer import UnitPrices, constant_unit, served_unit
from harness.cards.units.series import edited_part, read_unit_edit
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.parent import list_tool_schemas
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.resolution import resolving_once
from harness.plan.model.plan import Plan
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    PLAN_ROUNDS_SLOT,
    clear_plan,
    current_earlier_blocks,
    current_recorded_identity,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.texts import ASK_USER_NAME
from harness.settings import Settings
from harness.tools.asks import AskedOutput
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.units import held_currency_offers, own_block

from evals.planner_entry import graph_v2_fixture
from evals.planner_entry.entry import (
    RecordedSurface,
    TranslationCalls,
    apis_installed,
    eval_module,
    first_year_gaps,
    no_anchor_read,
    quiet_logs,
    recorded_surface,
)
from evals.planner_entry.recordings import (
    CASES_DIR,
    KINDS,
    PeriodReduction,
    Task,
    load_amendment_tasks,
    load_recording,
    load_tasks,
    plan_change_task,
    plan_changes_on,
    stray_recordings,
)
from evals.planner_entry.request_edits import ModelRequest
from evals.planner_entry.run_types import (
    EntrySettings,
    EntrySurface,
    PlannerTools,
    TranslationSurface,
    period_reductions,
    plan_period_reduction,
)

MINIMUM_TASKS = 60

UNIT_WORDS = re.compile(
    r"US dollars?|\bUSD\b|\bdollars?\b|\beuros?\b|current prices|constant prices|constant \d{4}",
    re.IGNORECASE,
)
MINIMUM_REFUSAL_TASKS = 2

Step = list[tuple[str, dict[str, Any]]]


SCRIPTED_USAGE = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=1000,
    cached_content_token_count=600,
    candidates_token_count=40,
    thoughts_token_count=7,
)


class ScriptedModel:
    """Answers each streamed generation with the next step of `script`, and past its end with text.

    `client` is a separate google-genai client, so the planner's model and its turn budget run as
    they do against the API.
    """

    def __init__(self, script: Sequence[Step] = ()) -> None:
        self.script = list(script)
        self.requests: list[ModelRequest] = []
        self.client = Client(api_key="scripted")
        self.client.aio.models.generate_content_stream = self.open

    async def open(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        self.requests.append(
            ModelRequest(
                model=model,
                contents=[
                    types.Content.model_validate(content).model_copy(deep=True)
                    for content in contents
                ],
                config=types.GenerateContentConfig.model_validate(config or {}).model_copy(
                    deep=True
                ),
            )
        )
        return self._answer(len(self.requests) - 1)

    async def _answer(self, index: int) -> AsyncIterator[types.GenerateContentResponse]:
        if index >= len(self.script):
            parts = [types.Part.from_text(text="done")]
        else:
            parts = [
                types.Part.from_function_call(name=name, args=args)
                for name, args in self.script[index]
            ]
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=parts),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=SCRIPTED_USAGE,
        )


def _kinds(payload: Mapping[str, Any]) -> set[str]:
    return {requirement["kind"] for requirement in payload["evidence_requirements"]}


@dataclass(frozen=True)
class Payload:
    """One plan a task states. `asks` are those it is admitted under when they are not the task's."""

    label: str
    body: Mapping[str, Any]
    refusal: str | None
    years: PeriodReduction
    asks: Sequence[str | AskedOutput] | None = None


def task_payloads(task: Task) -> list[Payload]:
    reference = Payload(
        "reference", task.reference_payload, task.first_proposal_refusal, task.period_reduction
    )
    return [reference] + [
        Payload(
            f"alternative {index}",
            alt.payload,
            alt.first_proposal_refusal,
            alt.period_reduction or task.period_reduction,
            alt.asks,
        )
        for index, alt in enumerate(task.alternative_payloads)
    ]


_SCHEMAS: list[ToolSchema] = []


async def tool_schemas() -> list[ToolSchema]:
    """Listed once per process."""
    if not _SCHEMAS:
        _SCHEMAS.extend(await list_tool_schemas((data_mcp, analysis_mcp)))
    return _SCHEMAS


@dataclass(frozen=True)
class Served:
    state: dict[str, Any]
    surface_misses: list[str]


async def served_state(
    task: Task,
    recording: Mapping[str, Any],
    *,
    surface: PlannerTools | None = None,
) -> Served:
    """The state the served planner's entry on `task` leaves when its model drafts nothing."""
    surface = surface if surface is not None else RecordedSurface(recording.get("tools") or {})
    served = await eval_module("minimal_entry").served_run(
        task,
        recording,
        EntrySurface(tools=surface, translation=TranslationCalls({}, schemas=())),
        settings=EntrySettings(client=ScriptedModel().client, timeout_s=60.0),
    )
    if served.run.error is not None:
        raise RuntimeError(served.run.error)
    return Served(state=_stored(served.state), surface_misses=list(surface.misses))


async def constant_prices(
    task: Task,
    recording: Mapping[str, Any],
    calls: TranslationCalls,
    surface: RecordedSurface,
) -> None:
    """As production's price gate asks for a plan over several years. A dataset already in constant
    prices, or offering none, asks nothing.
    """
    state = cast(SessionState, (await served_state(task, recording)).state)
    currencies = held_currency_offers(state)
    async with surface.apis():
        for spec_id in held_sources(state):
            block = own_block(state, spec_id)
            served = served_unit(block) if block is not None else None
            if block is None or served is None or served.prices is UnitPrices.CONSTANT:
                continue
            unit = constant_unit([block], currency=served.currency, currencies=currencies)
            if unit is None:
                continue
            edit = await read_unit_edit(block, unit, currencies=currencies)
            # A refusal is an answer, which `calls` keeps.
            with contextlib.suppress(DefinitionNotResolvedError):
                if (answered := dataset_id(await edited_part(calls, edit))) is not None:
                    await read_dataset_definition(answered)


@dataclass(frozen=True)
class Admitted:
    """`accepted_run`'s proposals of one payload. `plan` is the plan before translation."""

    state: dict[str, Any]
    calls: list[dict[str, Any]]
    plan: Plan | None
    translation: dict[str, object] | None
    error: str | None
    timed_out: bool
    surface_misses: list[str]


async def accepted_run(
    task: Task,
    recording: Mapping[str, Any],
    payload: Payload,
    translation: TranslationSurface | None = None,
    *,
    timeout_s: float = 60.0,
    surface: RecordedSurface | None = None,
) -> Admitted:
    """`payload` proposed through the function the served planner's `plan` tool calls.

    A payload refused for a sum the user was not asked about is proposed again once the scripted
    user picks adding them. Without `translation`, the plan is admitted and not translated.
    """
    surface = surface if surface is not None else RecordedSurface(recording.get("tools") or {})
    if payload.asks is not None:
        task = task.model_copy(update={"asks": list(payload.asks)})
    state = (await served_state(task, recording, surface=surface)).state
    translate = (
        None
        if translation is None
        else build_translate(
            surface=translation,
            resolve_entities=translation.resolve_entities,
            anchor_read=no_anchor_read,
            describe_nodes=translation.describe_nodes,
        )
    )
    calls: list[dict[str, Any]] = []
    recorded: list[Plan | None] = []

    async def translated(call: PlannerCall) -> dict[str, object]:
        recorded.append(load_plan(call.state))
        assert translate is not None
        return await translate(call)

    async def propose(number: int) -> dict[str, Any]:
        # As the served planner's `plan` tool does before a first draft.
        PLAN_ROUNDS_SLOT.write(state, 0)
        clear_plan(state)
        call = DraftCall(state, call_id=f"propose_{number}")
        held = {"name": PLAN_NAME, "args": dict(payload.body), "response": None}
        calls.append(held)
        if translate is None:
            answer = await planner_tools.propose_reading_sources(
                call, payload.body, surface=surface, stated_scope=None
            )
            if answer.get("outcome") == "ok":
                recorded.append(load_plan(state))
        else:
            answer = await planner_tools.propose_and_translate(
                call,
                lambda: None,
                arguments=payload.body,
                translate=translated,
                surface=surface,
                stated_scope=None,
            )
        held["response"] = answer
        return answer

    async def proposals() -> None:
        first = await propose(1)
        if first.get("code") != ProblemCode.COMBINATION_UNASKED.value:
            return
        # Kept as the served planner keeps them: the refusal, the ask and the user's pick.
        note_step(state, SessionStep(kind="response", name=PROPOSE_PLAN.call, body=first))
        ask = {
            "message": "Do these two datasets add up without counting a flow twice?",
            "options": [dict(option) for option in COMBINATION_OPTIONS],
        }
        asked = planner_tools.ask_user(
            DraftCall(state, call_id="ask_1"),
            lambda: None,
            candidates=[],
            recommended_spec_id=None,
            rationale=None,
            **ask,
        )
        calls.append({"name": ASK_USER_NAME, "args": ask, "response": asked})
        pending = state.pop(planner_tools.PENDING_ASK_STATE_KEY)
        note_step(state, SessionStep(kind="call", call_id=pending["call_id"], args=pending["args"]))
        note_answer(state, "", reply={"kind": "option", "spec_id": COMBINE_OPTION})
        await propose(2)

    conversation = ConversationState(conversation_id=f"eval-{task.id}")
    conversation.turn.specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
    error: str | None = None
    limit = asyncio.timeout(timeout_s)
    budget = current_turn_budget.set(TurnBudget.from_settings(Settings(), fallback_model=None))
    identities = current_recorded_identity.set(conversation.recorded_identity)
    blocks = current_earlier_blocks.set(conversation.earlier_blocks)
    words = current_user_message.set(task.question if task.user_message_searched else None)
    try:
        async with limit, apis_installed(surface):
            with resolving_once(state):
                await proposals()
    except Exception as exc:
        if not limit.expired():
            error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"[:3000]
    finally:
        # As the served adapter does however its entry ends.
        store_searched_pin_readings(state)
        current_user_message.reset(words)
        current_earlier_blocks.reset(blocks)
        current_recorded_identity.reset(identities)
        current_turn_budget.reset(budget)
    last = calls[-1]["response"] if calls and calls[-1]["name"] == PLAN_NAME else None
    return Admitted(
        state=state,
        calls=calls,
        plan=recorded[-1] if recorded else None,
        translation=(
            None if translate is None or not isinstance(last, dict) else last.get("translation")
        ),
        error=error,
        timed_out=limit.expired(),
        surface_misses=list(surface.misses),
    )


def proposed(task: Task) -> list[tuple[Task, Payload]]:
    return [
        (proposer, payload)
        for proposer in (task, *plan_changes_on(task))
        for payload in task_payloads(proposer)
    ]


async def drafted(
    task: Task, recording: Mapping[str, Any], *, surface: RecordedSurface | None = None
) -> list[tuple[Task, Payload]]:
    """A lowering states each pinned read's parties by its reading's labels, "Africa (DAC)" where
    the task says "Africa", so its translation resolves other names.
    """
    found: list[tuple[Task, Payload]] = []
    for proposer, payload in proposed(task):
        run = await accepted_run(proposer, recording, payload, surface=surface)
        if run.plan is None:
            continue
        picks = {"combine": COMBINE_OPTION} if payload.refusal else {}
        readings = Readings.from_state(run.state, picks=picks)
        try:
            body = proposal_arguments(lower(project(Proposal(**payload.body), readings), readings))
        except (DraftError, InexpressibleError):
            continue
        if body != dict(payload.body):
            found.append(
                (
                    proposer,
                    dataclasses.replace(payload, label=f"{payload.label} drafted", body=body),
                )
            )
    return found


def _stored(value: Any) -> Any:
    """As the turn store keeps a state."""
    return json.loads(json.dumps(value, allow_nan=False))


async def propose(task: Task, payload: Payload, translation: TranslationCalls) -> list[str]:
    run = await accepted_run(task, load_recording(task.recording_id), payload, translation)
    faults = _faults(run, payload.body, payload.refusal, payload.years)
    if faults or run.plan is None:
        return faults
    return translation_faults(run, translation)


def translation_faults(run: Admitted, translation: TranslationCalls) -> list[str]:
    """Each call the recording has no answer for, else the referral the translation ended on."""
    if translation.misses:
        return [f"no recording for {key}" for key in dict.fromkeys(translation.misses)]
    answer = run.translation or {}
    if answer.get("outcome") == "ok":
        return []
    return [
        f"translation {answer.get('kind') or answer.get('code')}: "
        f"{answer.get('constraint')}@{answer.get('requirement_id')}: "
        f"{str(answer.get('reason') or answer.get('message'))[:300]}"
    ]


def _faults(
    run: Admitted,
    payload: Mapping[str, Any],
    refusal: str | None,
    years: PeriodReduction,
) -> list[str]:
    if run.error is not None:
        return [run.error.splitlines()[0]]
    responses = [call["response"] or {} for call in run.calls if call["name"] == PLAN_NAME]
    faults = []
    if refusal is not None:
        first = responses[0] if responses else {}
        if first.get("code") != refusal:
            faults.append(
                f"first proposal answered {first.get('outcome')}/{first.get('code')}: "
                f"{str(first.get('message'))[:300]}, not {refusal}"
            )
        if ASK_USER_NAME not in [call["name"] for call in run.calls]:
            faults.append("the entry never asked the user")
    plan = run.plan
    if plan is None:
        last = responses[-1] if responses else {}
        faults.append(
            f"not accepted: {last.get('outcome')}/{last.get('code')}: "
            f"{str(last.get('message'))[:400]}"
        )
    elif {r.kind for r in plan.evidence_requirements} != _kinds(payload):
        faults.append("the recorded plan's kinds differ from the payload's")
    elif (found := plan_period_reduction(period_reductions(plan))) != years:
        faults.append(f"period_reduction is {years.value}, but the plan's is {found.value}")
    if run.surface_misses:
        faults.append(f"the recording lacks {run.surface_misses}")
    return faults


async def check_task(task: Task, *, graph_projection: Mapping[str, Any] | None = None) -> list[str]:
    faults = []
    required, acceptable = set(task.required_kinds), set(task.acceptable_kinds)
    if unknown := sorted((required | acceptable) - set(KINDS)):
        faults.append(f"unknown kinds {unknown}")
    if not required <= acceptable:
        faults.append(f"required kinds {sorted(required - acceptable)} are not acceptable")
    if stray := sorted(set(task.required_one_of) - acceptable):
        faults.append(f"required_one_of kinds {stray} are not acceptable")
    if task.kind not in acceptable:
        faults.append(f"filed under {task.kind}, which no correct plan for it uses")
    if task.neighbour is not None and task.neighbour.kind in acceptable | {task.kind}:
        faults.append(f"neighbour {task.neighbour.kind} is a kind a correct plan may use")
    named = bool(UNIT_WORDS.search(task.question) or UNIT_WORDS.search(task.brief))
    if named != task.unit_asked:
        faults.append(
            f"unit_asked is {task.unit_asked}, but the question or brief names {'a' if named else 'no'} unit"
        )
    if task.reference_payload.get("question") != task.brief:
        faults.append("the reference payload's question is not the brief")
    if not (CASES_DIR / task.kind / task.id / "task.json").exists():
        faults.append("the task's folder is not named for its id")
    witnessed: set[str] = set()
    try:
        held = load_recording(task.id).get("translation") or {}
        if graph_projection is not None:
            held = graph_v2_fixture.project(held, graph_projection)
    except Exception as exc:
        faults.append(f"recording: {type(exc).__name__}: {exc}")
        held = {}
    translation = TranslationCalls(held, schemas=await tool_schemas())
    for payload in task_payloads(task):
        label, kinds = payload.label, _kinds(payload.body)
        # A payload with separate asks answers a reading the task's asks do not state, so it says
        # nothing of the kinds a run on those asks may use.
        if payload.asks is None:
            witnessed |= kinds
        if not required <= kinds:
            faults.append(f"{label} lacks required kinds {sorted(required - kinds)}")
        if task.required_one_of and not kinds & set(task.required_one_of):
            faults.append(f"{label} uses none of {sorted(task.required_one_of)}")
        translation.misses.clear()
        try:
            faults += [f"{label}: {fault}" for fault in await propose(task, payload, translation)]
        except Exception as exc:
            faults.append(f"{label}: {type(exc).__name__}: {exc}")
    # The recording has the calls of each plan-change re-draft too.
    for view in plan_changes_on(task):
        translation.misses.clear()
        faults += [f"{view.id}: {fault}" for fault in await _redraft_faults(view, translation)]
    # A lowered draft can name parties by their readings' labels, so the recording has those calls
    # too. A payload that faulted already says the task is broken, so none is lowered then.
    try:
        lowered = [] if faults else await drafted(task, load_recording(task.recording_id))
    except Exception as exc:
        faults.append(f"drafted: {type(exc).__name__}: {exc}")
        lowered = []
    for proposer, payload in lowered:
        translation.misses.clear()
        try:
            found = await propose(proposer, payload, translation)
        except Exception as exc:
            found = [f"{type(exc).__name__}: {exc}"]
        faults += [f"{payload.label}: {fault}" for fault in found]
    if not faults:
        translation.misses.clear()
        try:
            recording = load_recording(task.id)
            reads = RecordedSurface(recording["tools"])
            await constant_prices(task, recording, translation, reads)
            if missed := [*translation.misses, *reads.misses]:
                faults.append(
                    f"the recording holds no answer for {len(missed)} reads in constant "
                    f"prices, so record it again: {missed[0][:160]}"
                )
        except Exception as exc:
            faults.append(f"constant prices: {type(exc).__name__}: {exc}")
    if not faults and (unasked := translation.unasked()):
        faults.append(
            f"the recording holds {len(unasked)} translation answers no payload asks for, "
            f"so record it again: {unasked[0][:160]}"
        )
    try:
        recording = load_recording(task.id)
        shown = await served_state(task, recording)
        if gaps := await first_year_gaps(shown.state, recording):
            faults.append(
                f"the recording holds no answer for {len(gaps)} first-year reads, so record "
                f"it again: {gaps[0][:160]}"
            )
    except Exception as exc:
        faults.append(f"first-year reads: {type(exc).__name__}: {exc}")
    if witnessed != acceptable:
        faults.append(
            f"acceptable kinds {sorted(acceptable)} differ from those its plans use, "
            f"{sorted(witnessed)}"
        )
    return faults


async def check_amendment(task: Task) -> list[str]:
    amendment = task.amendment
    assert amendment is not None
    if not amendment.asks_new:
        return await check_plan_change(task)
    return await check_new_question(task)


async def check_new_question(task: Task) -> list[str]:
    """The served planner, scripted to read the amendment as a new question, has to hand back the
    words of a message `new_question_in` accepts: the user's answer on a run that resumed on one,
    else the amendment. Otherwise no served run names the message right.
    """
    amendment = task.amendment
    assert amendment is not None
    script: list[Step] = [[("plan", {"steps": [], "new_question": True})]]
    taken = "amendment"
    if amendment.answer is not None:
        ask = {"questions": [{"question": "What would you like to ask?"}]}
        script.insert(0, [("ask_user", ask)])
        taken = "answer"
    faults = []
    if taken not in amendment.accepted:
        faults.append(f"`new_question_in` does not accept the {taken} the served planner takes")
    recording = load_recording(task.recording_id)
    try:
        run = await eval_module("minimal_entry").minimal_entry(
            task,
            recording,
            recorded_surface(recording, schemas=await tool_schemas()),
            settings=EntrySettings(client=ScriptedModel(script).client, timeout_s=60.0),
        )
    except Exception as exc:
        return [*faults, f"entry: {type(exc).__name__}: {exc}"]
    if run.error:
        faults.append(run.error.splitlines()[0])
    if run.stop_reason != "new_question":
        faults.append(f"ended {run.stop_reason}, not new_question")
    handed_back = run.fields.get("new_question")
    if handed_back != (expected := amendment.handed_back(taken)):
        faults.append(f"handed back {handed_back!r}, not the {taken}'s words {expected!r}")
    return faults


async def check_plan_change(task: Task) -> list[str]:
    view = plan_change_task(task)
    held = load_recording(view.recording_id).get("translation") or {}
    return await _redraft_faults(view, TranslationCalls(held, schemas=await tool_schemas()))


async def _redraft_faults(view: Task, translation: TranslationCalls) -> list[str]:
    (payload,) = task_payloads(view)
    try:
        return [f"re-draft: {fault}" for fault in await propose(view, payload, translation)]
    except Exception as exc:
        return [f"re-draft: {type(exc).__name__}: {exc}"]


def coverage_faults(tasks: Sequence[Task]) -> list[str]:
    faults = []
    if len(tasks) < MINIMUM_TASKS:
        faults.append(f"{len(tasks)} tasks, at least {MINIMUM_TASKS} wanted")
    ids = Counter(task.id for task in tasks)
    faults += [f"id {name!r} is used {count} times" for name, count in ids.items() if count > 1]
    required = Counter(kind for task in tasks for kind in set(task.required_kinds))
    faults += [f"no task requires {kind}" for kind in KINDS if not required[kind]]
    neighboured = {task.kind for task in tasks if task.neighbour is not None}
    faults += [f"no {kind} task names a neighbour" for kind in KINDS if kind not in neighboured]
    refusals = sum(task.first_proposal_refusal is not None for task in tasks)
    if refusals < MINIMUM_REFUSAL_TASKS:
        faults.append(f"{refusals} refusal tasks, at least {MINIMUM_REFUSAL_TASKS} wanted")
    stray = stray_recordings({task.id for task in tasks})
    faults += [f"{path.parent.name}/{path.name} is recorded for no task" for path in stray]
    return faults + layout_faults()


def _in_layout(parts: Sequence[str]) -> bool:
    match tuple(parts):
        case (_, _, "task.json" | "recording.json" | "reference.json"):
            return True
        case (_, _, "answers", name):
            return name.endswith(".json")
        case (_, _, "amendments", _, "amendment.json" | "reference.json"):
            return True
        case _:
            return False


def layout_faults(cases: Path = CASES_DIR) -> list[str]:
    """Names starting with `.`, such as the `.DS_Store` a file browser leaves, are left alone."""
    faults = []
    for path in sorted(cases.rglob("*")):
        parts = path.relative_to(cases).parts
        if not path.is_file() or any(part.startswith(".") for part in parts):
            continue
        where = "/".join(parts)
        if not _in_layout(parts):
            faults.append(f"{where} is outside the case layout")
            continue
        if parts[-2] == "answers":
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        folder = path.parent.name
        match parts[-1]:
            case "task.json":
                if body.get("id") != folder:
                    faults.append(f"{where} holds task {body.get('id')!r}")
                if body.get("kind") != parts[0]:
                    faults.append(f"{where} is a {body.get('kind')} task filed under {parts[0]}")
            case "recording.json" if body.get("task") != folder:
                faults.append(f"{where} records task {body.get('task')!r}")
            case "reference.json" if body.get("task_id") != folder:
                faults.append(f"{where} holds the references of {body.get('task_id')!r}")
            case "amendment.json":
                if body.get("id") != folder:
                    faults.append(f"{where} holds amendment {body.get('id')!r}")
                base = (body.get("amendment") or {}).get("base")
                if base != parts[1]:
                    faults.append(f"{where} amends {base!r}, filed under {parts[1]}")
    return faults


def _retired_graph_links(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        links = value.get("links")
        if isinstance(links, dict):
            for key in ("children", "documentation"):
                link = links.get(key)
                if isinstance(link, str):
                    parts = urlsplit(link)
                    path = parts.path
                    if path.startswith(("/api/graph/", "/api/v1/graph/")):
                        yield link
        for member in value.values():
            yield from _retired_graph_links(member)
    elif isinstance(value, list):
        for member in value:
            yield from _retired_graph_links(member)


def graph_recording_faults(cases: Path = CASES_DIR, *, tasks: set[str] | None = None) -> list[str]:
    faults = []
    for path in sorted(cases.rglob("*.json")):
        parts = path.relative_to(cases).parts
        if path.name != "recording.json" and path.parent.name != "answers":
            continue
        if len(parts) < 3 or (tasks is not None and parts[1] not in tasks):
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        where = "/".join(parts)
        faults.extend(
            f"{where} still records {link}" for link in sorted(set(_retired_graph_links(body)))
        )
    return faults


async def check_all(
    tasks: Sequence[Task],
    *,
    report: Callable[[Task, list[str]], None] | None = None,
    coverage: bool = True,
    graph_projections: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """The set's coverage faults are under `""`."""
    faults: dict[str, list[str]] = {}
    for task in tasks:
        found = await check_task(task, graph_projection=(graph_projections or {}).get(task.id))
        if report is not None:
            report(task, found)
        if found:
            faults[task.id] = found
    if coverage and (gaps := coverage_faults(tasks)):
        faults[""] = gaps
    return faults


def _print(task: Task, faults: list[str]) -> None:
    kinds = ",".join(sorted(_kinds(task.reference_payload)))
    neighbour = f" vs {task.neighbour.kind}" if task.neighbour else ""
    print(f"{'FAIL' if faults else 'ok  '}  {task.kind:<11} {task.id:<48} {kinds}{neighbour}")
    for fault in faults:
        print(f"      {fault}")


async def first_message(task: Task) -> str:
    model = ScriptedModel()
    recording = load_recording(task.recording_id)
    await eval_module("minimal_entry").minimal_entry(
        task,
        recording,
        recorded_surface(recording, schemas=await tool_schemas()),
        settings=EntrySettings(client=model.client, timeout_s=60.0),
    )
    return "\n\n".join(
        part.text
        for content in model.requests[0].contents
        if content.role == "user"
        for part in content.parts or []
        if part.text
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="comma-separated task ids; skips the coverage check")
    parser.add_argument("--show", metavar="ID", help="print the planner's brief for a task")
    parser.add_argument(
        "--require-v2-graph-links",
        action="store_true",
        help="fail if selected recordings still contain a retired Graph route",
    )
    parser.add_argument(
        "--offline-v2-graph-fixture",
        action="store_true",
        help="replay the archived Graph lookups against the separate local v2 responses",
    )
    args = parser.parse_args(argv)
    quiet_logs()
    tasks = load_tasks()
    amendments = load_amendment_tasks(tasks=tasks)
    if args.show:
        task = next((task for task in tasks if task.id == args.show), None)
        if task is None:
            raise SystemExit(f"unknown task id {args.show!r}")
        print(asyncio.run(first_message(task)))
        return 0
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [task for task in tasks if task.id in wanted]
        amendments = [task for task in amendments if task.id in wanted]
        if missing := wanted - {task.id for task in [*tasks, *amendments]}:
            raise SystemExit(f"unknown task ids {sorted(missing)}")
    graph_projections = (
        asyncio.run(graph_v2_fixture.replay()) if args.offline_v2_graph_fixture else None
    )
    faults = asyncio.run(
        check_all(
            tasks,
            report=_print,
            coverage=not args.only,
            graph_projections=graph_projections,
        )
    )
    if args.require_v2_graph_links:
        selected = {task.id for task in tasks} if args.only else None
        if old_graph := graph_recording_faults(tasks=selected):
            faults.setdefault("", []).extend(old_graph)
    for amendment in amendments:
        if found := asyncio.run(check_amendment(amendment)):
            faults[amendment.id] = found
        print(f"{'FAIL' if found else 'ok  '}  amendment   {amendment.id}")
        for fault in found:
            print(f"      {fault}")
    for gap in faults.get("", []):
        print(f"GAP   {gap}")
    by_kind = Counter(task.kind for task in tasks)
    print("filed per kind: " + ", ".join(f"{kind}={by_kind[kind]}" for kind in KINDS))
    total = len(tasks) + len(amendments)
    failed = len([key for key in faults if key])
    print(f"{total} tasks ({len(amendments)} amendments): {total - failed} pass, {failed} fail")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
