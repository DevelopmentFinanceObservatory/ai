"""The served planner's entry, which every arm runs (`arms.Arm.entry`), on one task.

The orchestrator's searches and hand-off replay from the recording
(`entry.orchestrator_state`), and the graph's `plan_start` node writes the brief and
asks, so the planner opens on the state a Studio turn hands it. The planner runs
through Studio's own adapter (`harness.agents.host.adapter.PlannerAdapter`), so each
run's brief, model calls and endings are Studio's. Its model calls go through the
probe's client (`entry.Probe.client`), which applies the arm's request edits
(`entry.RequestEdit`) and keeps each generation's usage in `calls`. `get_skill`,
Search and the source reads go to `surface.tools`; translation runs on
`surface.translation` (`harness.agents.planner.translate.tool.build_translate`). A
tool that raised ends its run refused, as it does in Studio
(`harness.agents.planner.run.TOOL_FAILED`); the entry raises what it raised, so a
fault of the eval's own is reported as one.

One builder reads every arm's record (`entry.attempt_run`); this entry builds its
`entry.Attempt` and nothing more. `proposals` holds one entry per `plan` call. A
call refused before admission is recorded as admission records a `propose_plan`
call it refuses on its arguments: `invalid_input` and its first problem's code. A
call cut off before it answered is `None`
(`harness.agents.planner.run.MinimalRun.proposals`).
The final translation is read where it left a plan standing (`_ending`): it compiled
the plan, or it was interrupted (it raised, the entry's time limit cancelled it, or
the session state it read could not be stored). The plan it read is the plan
recorded, and its answer, seconds, fault, unanswered calls and the session state it
read (which translates the plan again, `entry.translate_snapshot`) are the record's
translation; `draft_s` runs from the entry's start to its start. A translation
before it is the draft's, since the model read its answer and drafted again: its
seconds count in `draft_s`, and the faults dev did it are the draft's (`faults`,
`draft`), which voids the attempt (`run.py`); the final translation's are
`translate`'s. An interrupted translation's error is in `translation_error`, a
cancelled one as `entry.TRANSLATION_CANCELLED`, so `run.py` translates that plan
again from the snapshot. A run with no plan standing records no plan and no
translation, and every translation's faults are the draft's.
The entry holds each run's record (`MinimalRun`) from its start, so a run the time
limit or an exception cuts off keeps its plan calls, outcomes and proposals. Each
run, the first and one resuming on the user's answer, has a turn budget of its own,
and `budget_closed` is the code of the last one that closed.

Its record fields beside those every record holds and those `entry.attempt_run`
reads are `new_question`, the words an amendment run handed back, and the planner's
own (`minimal_fields`): the brief's skills, each skill read with the generation that
asked for it, that generation's seconds and thinking tokens and the page's tokens,
the problems every answer listed, by code and whole with each `say` and `fix`
(`problems`, one list per answer), the plan calls and generations, lowering
seconds, the fields the server wrote for the model, and the prefix and brief in
o200k tokens. Beside them the entry keeps each model response's calls with their
arguments (`responses`) and each tool call the planner made with its
arguments and its answer (`tool_calls`, `ToolLog`), each read of the
stated-scope reader among them, and whether the run had a reader
(`stated_scope`), which the replay of the record serves again verbatim
(`replay_drafts`). Every parameter of the adapter that reads outside the run is in
`DOORS`, and every other one in `NOT_DOORS`.

An amendment task drafts the whole program again: the brief carries the prior plan
as a draft (`harness.agents.host.switch_outcome.program_of`), where the draft vocabulary states
it (`prior_projected`, as the served run projected it), else as the card's
steps in words (`replanned`), and the user's change. A run that reads the change as
a new question ends `new_question`, with the words it hands back under
`new_question`: the user's answer on a run that resumed on one, else the change
(`harness.agents.planner.run`). A run that ends on an ask resumes once on the answer the
task scripts, in a run whose brief carries the question and the answer.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import traceback
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

import tiktoken
from common.apis.errors import LiveApisError
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.call import PlannerCall
from harness.agents.planner.prompt.declaration import declarations
from harness.agents.planner.prompt.instruction import INSTRUCTION
from harness.agents.planner.pydantic_run import PlannerResponse
from harness.agents.planner.run import MinimalRun
from harness.agents.planner.submit.alignment.pins import save_aligned_pin
from harness.agents.planner.tools import load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.graph.nodes.planning import plan_start
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    AlignedPin,
    current_earlier_blocks,
    current_recorded_identity,
)
from harness.plan.state.slot import SessionState
from harness.public_mcp.catalogue import compact_json
from harness.settings import Settings
from harness.turn import transcript
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.node import Next, NodeCtx, StopScope, TurnKey
from harness.turn.slots.budgets import pending_action
from harness.turn.slots.keys import ORCHESTRATOR_PENDING_KEY, ORCHESTRATOR_SPECS_KEY
from harness.turn.transcript import Transcript

from evals.planner_entry.attribution import FAULT_OUTCOMES, TRANSIENT_ANSWER
from evals.planner_entry.entry import (
    TRANSLATION_CANCELLED,
    EntryEnded,
    RecordedResolver,
    TaskStateError,
    apis_installed,
    inputs_digest,
    no_anchor_read,
    orchestrator_state,
)
from evals.planner_entry.recordings import RecordingMismatchError, Task
from evals.planner_entry.request_edits import Probe, live_client
from evals.planner_entry.run_types import (
    Attempt,
    EntryRun,
    EntrySettings,
    EntrySurface,
    PlannerTools,
    attempt_run,
)

_ENCODING = tiktoken.get_encoding("o200k_base")
_PRINCIPAL = "eval"


def tokens(text: str) -> int:
    """`text`'s length in o200k tokens, the count the repo's surface bounds use."""
    return len(_ENCODING.encode(text))


def prefix_tokens() -> int:
    """The minimal planner's static prefix in o200k tokens: its instruction, and each
    declaration as compact JSON."""
    return tokens(INSTRUCTION) + sum(
        tokens(compact_json(declaration.model_dump(mode="json", exclude_none=True)))
        for declaration in declarations()
    )


class TranslationRaised(EntryEnded):
    """A translation raised, or the session state it read could not be stored; the
    entry ends on the plan it was given."""


@dataclass
class _Translation:
    """Production's translation, timed per call. Each call notes the plan on record
    as it started (`recorded`) and as it left it (`translated`, where it answered),
    the session state it read (`snapshot`), when it started, its seconds, what it
    answered, the calls its surface could not answer (`misses`), and the faults the
    translation's fault watch (`live_surface.FaultWatch`) kept during it, where the
    surface has one. A call that raises, or whose session state cannot be
    stored, is noted in `error` and ends the run (`TranslationRaised`); one the entry's
    time limit cancels is noted as `entry.TRANSLATION_CANCELLED`."""

    surface: Any
    translate: Any = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    _translate: Any = field(init=False)

    def __post_init__(self) -> None:
        self._translate = self.translate or build_translate(
            surface=self.surface,
            resolve_entities=self.surface.resolve_entities,
            anchor_read=no_anchor_read,
            describe_nodes=self.surface.describe_nodes,
        )

    @property
    def watched(self) -> list[dict[str, str]] | None:
        faults = getattr(self.surface, "faults", None)
        return faults if isinstance(faults, list) else None

    @property
    def last(self) -> dict[str, Any] | None:
        return self.calls[-1] if self.calls else None

    async def __call__(self, call: PlannerCall) -> dict[str, object]:
        watched = self.watched
        misses = self.surface.misses
        held: dict[str, Any] = {
            "started": time.perf_counter(),
            "recorded": load_plan(call.state),
            "translated": None,
            "snapshot": None,
            "faults_from": len(watched) if watched is not None else 0,
            "misses_from": len(misses),
            "seconds": None,
            "answer": None,
            "error": None,
        }
        self.calls.append(held)
        try:
            try:
                held["snapshot"] = json.loads(json.dumps(call.state, allow_nan=False))
            except (ValueError, TypeError) as exc:
                # The plan cannot be translated again, so it is not translated.
                held["error"] = f"the session state is not storable: {exc}"[:600]
                raise TranslationRaised(held["error"]) from None
            held["answer"] = await self._translate(call)
            held["translated"] = load_plan(call.state)
        except asyncio.CancelledError:
            held["error"] = TRANSLATION_CANCELLED
            raise
        except TranslationRaised:
            raise
        except Exception as exc:
            held["error"] = f"{type(exc).__name__}: {exc}"[:600]
            raise TranslationRaised(held["error"]) from exc
        finally:
            held["seconds"] = round(time.perf_counter() - held["started"], 3)
            held["faults_to"] = len(watched) if watched is not None else 0
            held["misses"] = list(misses[held["misses_from"] :])
        return held["answer"]

    def faults(self, ending: _Ending) -> dict[str, list[dict[str, str]]]:
        """The faults the fault watch kept, by stage. A translation whose answer the
        model read, and any whose answer is a fault outcome
        (`attribution.FAULT_OUTCOMES`), is the draft's (`draft`): each but the last of
        a run that recorded a plan, every one of a run that did not. The last
        translation of a run that recorded a plan is `translate`'s. Empty where the
        surface keeps no faults."""
        watched = self.watched
        if watched is None or not self.calls:
            return {}
        planned = ending is not _Ending.REFUSED
        read = self.calls[:-1] if planned else self.calls
        draft: list[dict[str, str]] = []
        for number, held in enumerate(read, start=1):
            draft += watched[held["faults_from"] : held["faults_to"]]
            outcome = str((held["answer"] or {}).get("outcome"))
            if outcome in FAULT_OUTCOMES:
                draft.append(
                    {"kind": TRANSIENT_ANSWER, "detail": f"translation {number}: {outcome}"}
                )
        return {
            "draft": draft,
            "translate": watched[self.calls[-1]["faults_from"] :] if planned else [],
        }


# The parameters of `PlannerAdapter`, with those of `PlannerAdapter` it passes
# on, through which a run reads anything outside itself. The entry passes each one so
# that the record keeps what it read (`ToolLog`) or so that a caller can replace it
# (`translate`, `EntrySettings.client`), and the replay of the record replaces each
# (`replay_drafts.replay_record`).
DOORS = frozenset({"surface", "translate", "client", "stated_scope"})
# The adapter's other parameters, which read nothing outside the run: its settings
# and the list each run's record goes to.
NOT_DOORS = frozenset({"settings", "agent_settings", "records"})

# The name a read of the stated-scope reader is kept under in `ToolLog.calls`, beside
# the tools' own names.
STATED_SCOPE_READ = "stated_scope"


class ToolLog:
    """The planner's tools (`surface`) and its stated-scope reader (`reader`), keeping
    each model response's calls and each tool call or read with its answer, as the
    replay of the record serves them again (`replay_drafts`).

    `responses` holds, per model response in order, the function calls it made, each
    `{"name", "args"}`. `calls` holds each tool call the run made through `surface`,
    and each read of the stated-scope reader as a call of `STATED_SCOPE_READ` with
    arguments `{"texts"}`, in the order it started: the number of model responses
    received before it (`generation`), the tool, its arguments, and its answer as JSON
    (`answer`, a read's as its readings in order), or what it raised (`raised`: the
    exception's type, message and `retryable`, and under `live_apis` a
    `LiveApisError`'s `status` and `code`)."""

    def __init__(self, surface: PlannerTools) -> None:
        self._surface = surface
        self.responses: list[list[dict[str, Any]]] = []
        self.calls: list[dict[str, Any]] = []

    @property
    def misses(self) -> list[str]:
        return self._surface.misses

    def responded(self, event: object) -> None:
        """Keep the calls of `event` where it is a model response."""
        if isinstance(event, PlannerResponse):
            self.responses.append(
                [
                    {"name": part.function_call.name, "args": dict(part.function_call.args or {})}
                    for part in event.parts
                    if part.function_call is not None
                ]
            )

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: Any = None,
    ) -> ToolCallResult:
        held: dict[str, Any] = {
            "generation": len(self.responses),
            "tool": op,
            "arguments": json.loads(json.dumps(dict(arguments), default=str)),
        }
        self.calls.append(held)
        try:
            result = await self._surface.call_tool(
                op=op, arguments=arguments, on_progress=on_progress
            )
        except Exception as exc:
            held["raised"] = _raised(exc)
            raise
        held["answer"] = result.model_dump(mode="json")
        return result

    def reader(self, read: StatedScopeReader) -> StatedScopeReader:
        """`read`, keeping each read in `calls` as a call of `STATED_SCOPE_READ`."""

        async def kept(texts: Sequence[str]) -> Sequence[Any]:
            held: dict[str, Any] = {
                "generation": len(self.responses),
                "tool": STATED_SCOPE_READ,
                "arguments": {"texts": list(texts)},
            }
            self.calls.append(held)
            try:
                readings = await read(texts)
            except Exception as exc:
                held["raised"] = _raised(exc)
                raise
            held["answer"] = [reading.model_dump(mode="json") for reading in readings]
            return readings

        return kept


def _raised(exc: Exception) -> dict[str, Any]:
    """What `exc` is kept as in `ToolLog.calls`."""
    raised: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": str(exc)[:2000],
        "retryable": getattr(exc, "retryable", None),
    }
    if isinstance(exc, LiveApisError):
        raised["live_apis"] = {"status": exc.status, "code": exc.code}
    return raised


class _Ending(StrEnum):
    """How a run's plan calls ended, which every record field is read from
    (`_ending`)."""

    # The last translation compiled the plan.
    COMPILED = "compiled"
    # The last translation raised, was cancelled, or could not snapshot the session
    # state: the plan admission recorded stands, untranslated.
    INTERRUPTED = "interrupted"
    # No plan stands: every call refused, or the run asked, handed back, or was cut off
    # before a translation ended it.
    REFUSED = "refused"


def _ending(run: MinimalRun | None, last: Mapping[str, Any] | None) -> _Ending:
    if last is not None and last["error"] is not None:
        return _Ending.INTERRUPTED
    if run is not None and last is not None and run.ending == "compiled":
        return _Ending.COMPILED
    return _Ending.REFUSED


async def minimal_entry(
    task: Task,
    recording: Mapping[str, Any],
    surface: EntrySurface,
    *,
    settings: EntrySettings,
    translate: Callable[[PlannerCall], Awaitable[dict[str, object]]] | None = None,
) -> EntryRun:
    """One run of the served planner on `task` (the module docstring). `translate`
    stands in for production's translation over `surface.translation`, as the replay
    of recorded drafts translates (`replay_drafts.untranslated`)."""
    served = await served_run(task, recording, surface, settings=settings, translate=translate)
    return served.run


@dataclass(frozen=True)
class ServedRun:
    """One entry of the served planner: its record (`run`) and the session state the
    entry left (`state`)."""

    run: EntryRun
    state: dict[str, Any]


async def served_run(
    task: Task,
    recording: Mapping[str, Any],
    surface: EntrySurface,
    *,
    settings: EntrySettings,
    translate: Callable[[PlannerCall], Awaitable[dict[str, object]]] | None = None,
    aligned: Sequence[Mapping[str, Any]] = (),
) -> ServedRun:
    """`minimal_entry`, with the session state the entry left. The state holds the
    pins Search compiled on options the user's words state that `aligned` names
    (`harness.plan.state.plan_slots.AlignedPin` as JSON, `house_policy.resolve_pin`) from before
    `plan_start`, as production holds a compiled pin."""
    inputs = inputs_digest(task, recording)
    probe = Probe()
    client = probe.client(
        settings.client if settings.client is not None else live_client(), edits=settings.edits
    )
    resolver = RecordedResolver(recording["searches"])
    state = await orchestrator_state(task, resolver)
    if resolver.left():
        raise RecordingMismatchError(f"{task.id}: {resolver.left()} recorded searches went unasked")
    for pin in aligned:
        save_aligned_pin(state, AlignedPin.model_validate(pin), warnings=())
    action = pending_action(state)
    state.pop(ORCHESTRATOR_PENDING_KEY, None)
    if action is None or action.kind != "plan":
        raise TaskStateError(f"{task.id}: plan recorded {action}")
    log = ToolLog(surface.tools)
    ctx = NodeCtx[Any](
        key=TurnKey(_PRINCIPAL, f"eval-{task.id}", 1),
        inputs={"message": task.question},
        state=state,
        transcript=Transcript([transcript.user_message(task.question)]),
        emit=log.responded,
        stop=StopScope(),
    )
    # The entry's time starts before `plan_start` runs, as a served turn's does.
    started = time.perf_counter()
    opened = await plan_start.run(ctx, action.model_dump(mode="json"))
    assert isinstance(opened, Next)
    state = json.loads(json.dumps(ctx.state, allow_nan=False))
    ctx = dataclasses.replace(ctx, state=state)
    conversation = ConversationState(conversation_id=ctx.key.conversation_id)
    conversation.turn.specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
    translation = (
        _Translation(surface.translation)
        if translate is None
        else _Translation(surface.translation, translate=translate)
    )
    runs: list[MinimalRun] = []
    adapter = PlannerAdapter(
        settings=Settings(),
        agent_settings=AgentSettings(),
        surface=log,
        translate=translation,
        client=client,
        stated_scope=(
            log.reader(settings.stated_scope) if settings.stated_scope is not None else None
        ),
        records=runs,
    )
    budgets: list[TurnBudget] = []
    error: str | None = None
    raised: BaseException | None = None
    timed_out = False
    limit = asyncio.timeout(settings.timeout_s)
    try:
        async with limit, apis_installed(surface.tools):
            answer: dict[str, Any] | None = None
            while True:
                # Each request of the entry runs under a budget of its own, as each
                # request of a served turn does.
                budgets.append(TurnBudget.from_settings(Settings(), fallback_model=None))
                probe.next_request()
                budget = current_turn_budget.set(budgets[-1])
                identities = current_recorded_identity.set(conversation.recorded_identity)
                blocks = current_earlier_blocks.set(conversation.earlier_blocks)
                words = current_user_message.set(
                    task.question if task.user_message_searched else None
                )
                try:
                    await adapter(
                        ctx=ctx,
                        question=task.question,
                        readings=(),
                        prior_plan=(
                            task.amendment.prior_plan if task.amendment is not None else None
                        ),
                        amendment=task.amendment.text if task.amendment is not None else None,
                        answer=answer,
                    )
                finally:
                    current_user_message.reset(words)
                    current_earlier_blocks.reset(blocks)
                    current_recorded_identity.reset(identities)
                    current_turn_budget.reset(budget)
                if runs and (failed := runs[-1].tool_error) is not None:
                    raise failed
                reply = _scripted_reply(task, runs)
                if reply is None:
                    break
                answer = _scripted_answer(state, reply)
    except TranslationRaised:
        pass
    except Exception as exc:
        timed_out = limit.expired()
        if not timed_out:
            raised = exc
            error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"[:3000]
    wall_s = time.perf_counter() - started
    run = _merged(runs)
    last = translation.last
    ending = _ending(run, last)
    # The final translation's, where it left a plan standing: compiled, or untranslated.
    held = last if ending is not _Ending.REFUSED else None
    return ServedRun(
        run=attempt_run(
            Attempt(
                inputs=inputs,
                state=state,
                calls=probe.calls,
                wall_s=wall_s,
                error=error,
                exception=raised,
                timed_out=timed_out,
                ending=_unplanned_ending(run),
                budget_closed=next(
                    (str(budget.closed["code"]) for budget in reversed(budgets) if budget.closed),
                    None,
                ),
                surface_misses=list(surface.tools.misses),
                output=_output(run),
                proposals=[] if run is None else run.proposals,
                recorded=None if held is None else held["recorded"],
                translates=True,
                translated=None if held is None else held["translated"],
                translation=None if held is None else held["answer"],
                translation_s=None if held is None else held["seconds"],
                translation_error=None if held is None else held["error"],
                translation_misses=[] if held is None else held["misses"],
                snapshot=None if held is None else held["snapshot"],
                draft_s=None if held is None else round(held["started"] - started, 3),
                faults=translation.faults(ending),
                fields={
                    **minimal_fields(run),
                    "responses": log.responses,
                    "tool_calls": log.calls,
                    "stated_scope": settings.stated_scope is not None,
                    "runs": len(runs),
                    **(_amendment_fields(runs, run) if task.amendment else {}),
                },
            )
        ),
        state=state,
    )


def _amendment_fields(runs: Sequence[MinimalRun], run: MinimalRun | None) -> dict[str, Any]:
    """An amendment entry's fields: whether its first run drafted from the prior plan
    as a program, as the served adapter projected it (`MinimalRun.replanned`), whether
    the last replanned from the card's words, the new question it handed back and,
    where it handed one back, the message whose words those are (`new_question_in`),
    which the summary scores against the task (`summarise.reduce_run`)."""
    named = None if run is None else run.new_question_in
    return {
        "prior_projected": bool(runs) and not runs[0].replanned,
        "replanned": run is not None and run.replanned,
        "new_question": None if run is None else run.new_question,
        **({"new_question_in": named} if named is not None else {}),
    }


def _scripted_reply(task: Task, runs: Sequence[MinimalRun]) -> str | None:
    """The answer the task scripts for the question the last run asked, when the run
    ended on an ask and the scripted answer is still unused. Only an amendment's
    `answer` is scripted, once."""
    last = runs[-1]
    answer = task.amendment.answer if task.amendment is not None else None
    if last.ending != "asked" or last.asked is None or answer is None or len(runs) > 1:
        return None
    return answer


def _scripted_answer(state: Mapping[str, Any], text: str) -> dict[str, Any]:
    """The task's scripted answer `text` as Studio sends it to the pending ask: a pick
    of the option or candidate whose id or label it states, else the user's words."""
    asked = load_pending_ask(cast(SessionState, state))
    args = asked.args if asked is not None else {}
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
    reply = (
        {"kind": "option", "spec_id": picked}
        if picked is not None
        else {"kind": "text", "text": text}
    )
    return {"answers": {"q1": reply}}


def _merged(runs: Sequence[MinimalRun]) -> MinimalRun | None:
    """An entry's runs, the first and any that resumed on the user's answer, as one:
    the last run's ending and plan, every run's generations numbered on in order,
    and their reads, drafts, proposals and problems together."""
    if not runs:
        return None
    merged = dataclasses.replace(
        runs[-1],
        brief=runs[0].brief,
        generations=[],
        skill_reads=[],
        drafts=[],
        asks=[],
        second_plans=[],
        proposals=[],
        problems=Counter(),
        answers=[],
        server_set=[],
        lowering_s=0.0,
    )
    for run in runs:
        offset = len(merged.generations)
        merged.generations += [
            dataclasses.replace(g, number=g.number + offset) for g in run.generations
        ]
        merged.skill_reads += [
            dataclasses.replace(r, generation=r.generation + offset) for r in run.skill_reads
        ]
        merged.second_plans += [index + len(merged.drafts) for index in run.second_plans]
        merged.drafts += run.drafts
        merged.asks += run.asks
        merged.proposals += run.proposals
        merged.problems.update(run.problems)
        merged.answers += run.answers
        merged.server_set += run.server_set
        merged.lowering_s += run.lowering_s
    return merged


def _unplanned_ending(run: MinimalRun | None) -> str:
    """How a run that left no plan standing, raised nothing and was not cut off
    ended (`entry.Attempt.ending`)."""
    if run is None:
        return "no_plan"
    return _ENDINGS.get(run.ending) or run.code or "no_plan"


# The stop reason of each ending of a run that is not a refusal.
_ENDINGS = {"asked": "asked_user", "new_question": "new_question"}


def _output(run: MinimalRun | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "ending": run.ending,
        "code": run.code,
        "drafts": run.drafts,
        "asks": run.asks,
        "second_plans": run.second_plans,
        "brief": run.brief.text,
        "asked": run.asked,
        "refusal": run.refusal,
    }


def minimal_fields(run: MinimalRun | None) -> dict[str, Any]:
    """The record fields of the minimal planner's own (the module docstring)."""
    if run is None:
        return {"prefix_tokens": prefix_tokens()}
    by_number = {generation.number: generation for generation in run.generations}
    return {
        "skills_offered": list(run.brief.skills_offered),
        "skills_held_back": run.brief.skills_held_back,
        "skill_reads": [
            {
                "skill_id": read.skill_id,
                "path": read.path,
                "offset": read.offset,
                "generation": read.generation,
                "seconds": by_number[read.generation].seconds,
                "thinking_tokens": by_number[read.generation].thinking_tokens,
                "page_tokens": tokens(read.page),
            }
            for read in run.skill_reads
        ],
        "problems_by_code": dict(run.problems),
        "problems": run.answers,
        "generations": [
            {
                "number": g.number,
                "seconds": g.seconds,
                "prompt_tokens": g.prompt_tokens,
                "cached_tokens": g.cached_tokens,
                "output_tokens": g.output_tokens,
                "thinking_tokens": g.thinking_tokens,
                "called": list(g.called),
            }
            for g in run.generations
        ],
        "lowering_s": round(run.lowering_s, 3),
        "server_set": run.server_set,
        "prefix_tokens": prefix_tokens(),
        "brief_tokens": tokens(run.brief.text),
    }


__all__ = [
    "DOORS",
    "NOT_DOORS",
    "STATED_SCOPE_READ",
    "ServedRun",
    "ToolLog",
    "minimal_entry",
    "minimal_fields",
    "prefix_tokens",
    "served_run",
    "tokens",
]
