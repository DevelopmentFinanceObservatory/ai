"""Check every task with no model call: its plans hold, and the set covers what it must.

A scripted model proposes each task's reference plan, and each alternative, through
`entry.run_entry`, the same entry a live run takes, so this proves the recording
replays, the orchestrator's tools take the searches and the hand-off, and the real
`propose_plan` accepts the plan in that state. Each accepted plan then goes through
production's translation (`translator.tool.build_translate`) as `propose_plan` runs it:
each dataset requirement's source found by `discover_source` (its pin's block, the
windowed copy, a pin set aside, a fresh search), entity names resolved, and the
workflow compiled against the real tool schemas. Its calls are answered only from
what the recording holds under the exact arguments they send now, so a payload whose
translation asks anything else, or that does not compile, fails; the newest-year read
of a rolling step is left out, since it reads the data. A task with `first_proposal_refusal`
has to be refused with that code first, ask the user, and be accepted once the user
picks adding them. The reference plan, once accepted, has to do with its years what
the task's `period_reduction` says (`none` or `across_years`; `propose_plan` accepts
no plan that reads `unstated`), and an alternative what its own says when it states
one. The kinds a task's plans use together have to be exactly its
`acceptable_kinds`, and each has to use every one of its `required_kinds`.
`unit_asked` has to agree with whether the question or brief names a currency or price
basis (`UNIT_WORDS`).

The set has to hold at least `MINIMUM_TASKS` tasks, a task requiring each kind, and,
filed under each kind, a task naming a neighbour: the kind it is most easily mistaken
for, which no correct plan for it uses.

    just eval-planner-entry-validate
    just eval-planner-entry-validate --only share-health-oda-kenya
    just eval-planner-entry-validate --show share-health-oda-kenya   # the planner's first message
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from analysis_mcp.server import mcp as analysis_mcp
from compiler.surface import McpSurface, ToolSchema
from data_mcp.server import mcp as data_mcp
from entry import (
    KINDS,
    TASKS_DIR,
    AdapterRun,
    ModelRequest,
    PeriodReduction,
    RecordedSurface,
    Task,
    TranslationCalls,
    TranslationSurface,
    first_year_gaps,
    load_amendment_tasks,
    load_recording,
    load_tasks,
    period_reductions,
    plan_change_task,
    plan_changes_on,
    plan_period_reduction,
    quiet_logs,
    run_entry,
    stray_recordings,
    tool_calls,
)
from google.genai import Client, types
from harness.graph.state import ASK_FOR_QUESTION_KEY, NEW_QUESTION_KEY
from harness.turn_events import PLANNER_ASK
from submission.service import COMBINATION_OPTIONS, COMBINE_OPTION

MINIMUM_TASKS = 60

# The words a question or brief names a unit in: a currency, or a price basis.
UNIT_WORDS = re.compile(
    r"US dollars?|\bUSD\b|\bdollars?\b|\beuros?\b|current prices|constant prices|constant \d{4}",
    re.IGNORECASE,
)
MINIMUM_REFUSAL_TASKS = 2

Step = list[tuple[str, dict[str, Any]]]


# The usage every scripted generation reports, chunk and whole answer alike.
SCRIPTED_USAGE = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=1000,
    cached_content_token_count=600,
    candidates_token_count=40,
    thoughts_token_count=7,
)


class ScriptedModel:
    """Answers each streamed generation `client` is sent with the next step of
    `script`, as one chunk carrying `SCRIPTED_USAGE`; past its end, with text. Keeps
    every request it was sent in `requests`.

    `client` is a google-genai client of its own, so the planner's model on either
    runner, and the turn budget it keeps to, run as they do against the API.
    """

    def __init__(self, script: Sequence[Step] = ()) -> None:
        self.script = list(script)
        self.requests: list[ModelRequest] = []
        self.client = Client(api_key="scripted")
        # The client is this object's own, so its streamed call is the script's.
        self.client.aio.models.generate_content_stream = self.open  # ty: ignore[invalid-assignment]

    async def open(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        """The stream answering one request."""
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
    """One plan a task states: what `propose_plan` is sent, the refusal it answers
    first if any, and what the accepted plan does with its years."""

    label: str
    body: Mapping[str, Any]
    refusal: str | None
    years: PeriodReduction


def task_payloads(task: Task) -> list[Payload]:
    """`task`'s reference payload, then each alternative."""
    reference = Payload(
        "reference", task.reference_payload, task.first_proposal_refusal, task.period_reduction
    )
    return [reference] + [
        Payload(
            f"alternative {index}",
            alt.payload,
            alt.first_proposal_refusal,
            alt.period_reduction or task.period_reduction,
        )
        for index, alt in enumerate(task.alternative_payloads)
    ]


_SCHEMAS: list[ToolSchema] = []


async def tool_schemas() -> list[ToolSchema]:
    """The real data-mcp and analysis-mcp tool schemas, as the harness lists them,
    listed once per process."""
    if not _SCHEMAS:
        surface = McpSurface(sources={"data-mcp": data_mcp, "analysis-mcp": analysis_mcp})
        try:
            _SCHEMAS.extend(await surface.list_tools())
        finally:
            await surface.aclose()
    return _SCHEMAS


async def accepted_run(
    task: Task,
    recording: Mapping[str, Any],
    payload: Payload,
    translation: TranslationSurface | None = None,
    *,
    timeout_s: float = 60.0,
    surface: RecordedSurface | None = None,
    aligned: Sequence[Mapping[str, Any]] = (),
) -> AdapterRun:
    """The entry over `recording` in which a scripted model proposes `payload` and, when
    it is refused first, asks the user and proposes it again once they answer, cut
    after `timeout_s`. With `translation`, the recorded plan is translated over those
    calls. With `surface`, the planner's tool calls go to it (`entry.run_entry`), and
    the entry holds the compiled pins `aligned` names (`entry.run_entry`)."""
    propose_call = ("propose_plan", dict(payload.body))
    if payload.refusal is None:
        script: list[Step] = [[propose_call]]
        answers: list[Mapping[str, Any]] = []
    else:
        ask = (
            PLANNER_ASK,
            {
                "message": "Do these two datasets add up without counting a flow twice?",
                "options": [dict(option) for option in COMBINATION_OPTIONS],
            },
        )
        script = [[propose_call], [ask], [propose_call]]
        # The reply the studio's interrupt route sends for an answered pause.
        answers = [{"result": {"answers": {"q1": {"kind": "option", "spec_id": COMBINE_OPTION}}}}]
    return await run_entry(
        task,
        recording,
        prefix_cache=None,
        client=ScriptedModel(script).client,
        timeout_s=timeout_s,
        answers=answers,
        translation=translation,
        surface=surface,
        aligned=aligned,
    )


async def propose(task: Task, payload: Payload, translation: TranslationCalls) -> list[str]:
    """Every fault in proposing `payload` for `task` through the eval's entry, and in
    translating the plan it accepts over `translation` (`translation_faults`)."""
    run = await accepted_run(task, load_recording(task.recording_id), payload, translation)
    faults = _faults(run, payload.body, payload.refusal, payload.years)
    if faults or run.probe.plan is None:
        return faults
    return translation_faults(run, translation)


def translation_faults(run: AdapterRun, translation: TranslationCalls) -> list[str]:
    """Every fault in the translation of the plan `run` accepted: each call its
    recording holds no answer for, else the referral it ended on, by kind, the issue
    code that closed it (`constraint`) and the requirement it names."""
    if translation.misses:
        return [f"no recording for {key}" for key in dict.fromkeys(translation.misses)]
    answer = run.probe.translation or {}
    if answer.get("outcome") == "ok":
        return []
    return [
        f"translation {answer.get('kind') or answer.get('code')}: "
        f"{answer.get('constraint')}@{answer.get('requirement_id')}: "
        f"{str(answer.get('reason') or answer.get('message'))[:300]}"
    ]


def _faults(
    run: AdapterRun,
    payload: Mapping[str, Any],
    refusal: str | None,
    years: PeriodReduction,
) -> list[str]:
    if run.error is not None:
        return [run.error.splitlines()[0]]
    calls = tool_calls(run.records)
    responses = [call["response"] or {} for call in calls if call["name"] == "propose_plan"]
    faults = []
    if refusal is not None:
        first = responses[0] if responses else {}
        if first.get("code") != refusal:
            faults.append(
                f"first proposal answered {first.get('outcome')}/{first.get('code')}: "
                f"{str(first.get('message'))[:300]}, not {refusal}"
            )
        if PLANNER_ASK not in [call["name"] for call in calls]:
            faults.append("the entry never asked the user")
    plan = run.probe.plan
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


async def check_task(task: Task) -> list[str]:
    """Every fault in `task`: its fields, its kinds, and each plan it states."""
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
    if not (TASKS_DIR / f"{task.id}.json").exists():
        faults.append("the task file is not named for its id")
    witnessed: set[str] = set()
    try:
        held = load_recording(task.id).get("translation") or {}
    except Exception as exc:
        faults.append(f"recording: {type(exc).__name__}: {exc}")
        held = {}
    translation = TranslationCalls(held, schemas=await tool_schemas())
    for payload in task_payloads(task):
        label, kinds = payload.label, _kinds(payload.body)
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
    # The recording holds the calls each plan-change re-draft on this task makes too.
    for view in plan_changes_on(task):
        translation.misses.clear()
        faults += [f"{view.id}: {fault}" for fault in await _redraft_faults(view, translation)]
    if not faults and (unasked := translation.unasked()):
        faults.append(
            f"the recording holds {len(unasked)} translation answers no payload asks for, "
            f"so record it again: {unasked[0][:160]}"
        )
    try:
        recording = load_recording(task.id)
        shown = await run_entry(task, recording, prefix_cache=None, client=ScriptedModel().client)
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
    """Every fault in amendment task `task`. On a task asking a new question, for
    each value of `new_question_in` it accepts: a scripted planner that asks about
    the amendment when the task scripts an answer, then names that value with
    `starts_new_plan`, ends the entry on it, and the turn hands back the named
    message's text, or, for `none`, nothing, asking the user for their question. On
    a plan change, `check_plan_change`."""
    amendment = task.amendment
    assert amendment is not None
    if not amendment.asks_new:
        return await check_plan_change(task)
    faults = []
    for source in sorted(amendment.accepted):
        faults += [f"{source}: {fault}" for fault in await _check_source(task, source)]
    return faults


async def check_plan_change(task: Task) -> list[str]:
    """Every fault in plan-change task `task`'s re-draft: proposed as a first draft of
    its base task, less the asks the change removes (`entry.plan_change_task`), over
    the base task's recording, `propose_plan` accepts it, with the kinds it states, and
    its translation compiles from the calls the recording holds (`propose`). The base
    task's recording holds them (`record.py`), and `check_task` counts them as asked."""
    view = plan_change_task(task)
    held = load_recording(view.recording_id).get("translation") or {}
    return await _redraft_faults(view, TranslationCalls(held, schemas=await tool_schemas()))


async def _redraft_faults(view: Task, translation: TranslationCalls) -> list[str]:
    """Every fault in proposing and translating `view`'s re-draft (`propose`)."""
    (payload,) = task_payloads(view)
    try:
        return [f"re-draft: {fault}" for fault in await propose(view, payload, translation)]
    except Exception as exc:
        return [f"re-draft: {type(exc).__name__}: {exc}"]


async def _check_source(task: Task, source: str) -> list[str]:
    """`check_amendment` for the one value `source`."""
    amendment = task.amendment
    assert amendment is not None
    restart = (
        "propose_plan",
        {
            "starts_new_plan": True,
            "new_question_in": source,
            "amends_version": amendment.prior_plan["version"],
        },
    )
    script: list[Step] = [[restart]]
    if amendment.answer is not None:
        script.insert(0, [(PLANNER_ASK, {"message": "What would you like to ask?"})])
    try:
        run = await run_entry(
            task,
            load_recording(task.recording_id),
            prefix_cache=None,
            client=ScriptedModel(script).client,
            timeout_s=60.0,
        )
    except Exception as exc:
        return [f"entry: {type(exc).__name__}: {exc}"]
    faults = [run.error] if run.error else []
    handed_back = run.state.get(NEW_QUESTION_KEY)
    if handed_back != (expected := amendment.handed_back(source)):
        faults.append(f"handed back {handed_back!r}, not {expected!r}")
    asked = run.state.get(ASK_FOR_QUESTION_KEY) is True
    if asked != (source == "none"):
        faults.append(f"asked the user for their question: {asked}")
    return faults


def coverage_faults(tasks: Sequence[Task]) -> list[str]:
    """What the set lacks or leaves lying: tasks, a kind nothing requires, a kind with no
    neighbour task, refusal tasks, and recorded files no task uses."""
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
    return faults


async def check_all(
    tasks: Sequence[Task],
    *,
    report: Callable[[Task, list[str]], None] | None = None,
    coverage: bool = True,
) -> dict[str, list[str]]:
    """Each task's faults, by id, with the set's coverage faults under `""`."""
    faults: dict[str, list[str]] = {}
    for task in tasks:
        found = await check_task(task)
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
    """The user content of the planner's first request for `task`, as a live run sends it."""
    run = await run_entry(
        task,
        load_recording(task.id),
        prefix_cache=None,
        client=ScriptedModel().client,
        timeout_s=60.0,
    )
    return "\n\n".join(
        part.text
        for content in run.probe.requests[0].contents
        if content.role == "user"
        for part in content.parts or []
        if part.text
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="comma-separated task ids; skips the coverage check")
    parser.add_argument("--show", metavar="ID", help="print the planner's first message for a task")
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
    faults = asyncio.run(check_all(tasks, report=_print, coverage=not args.only))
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
    failed = len([key for key in faults if key])
    print(f"{len(tasks)} tasks: {len(tasks) - failed} pass, {failed} fail")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
