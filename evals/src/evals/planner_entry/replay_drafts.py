"""Replay an eval run's recorded drafts of the served planner through it again.

Each record of the arms `--arms` names is run again through the served planner's
entry (`minimal_entry.minimal_entry`), and so through Studio's adapter
(`harness.agents.host.adapter.PlannerAdapter`), on one state per record, with a
scripted model in place of Gemini that answers each generation with the calls the
record says it made, in order (`script`). Everything the served run does to a draft,
from lowering to admission, is the adapter's own. No model is called, and
translation does not run: each plan admission records is answered as not compiled
(`untranslated`), so the run goes on to the record's next generation, as the live run did
wherever a draft followed.

Each tool call and each stated-scope read the replayed run makes is answered with
the answer the record holds for it, verbatim (`ReplayedTools`, from the calls
`minimal_entry.ToolLog` kept): the next call recorded in the same generation, whose
tool and arguments must match. Nothing is rebuilt or answered in a call's place. A
call the record holds no answer for stops the run, and every draft from that
generation on stops at `unreplayable`; a call recorded with other arguments stops
them at `diverged`, with why, and so does a generation that ends with recorded calls
it did not make. A test holds every door the adapter reads through to one the replay
replaces (`minimal_entry.DOORS`). A record written before tool calls were kept holds
none, so its drafts replay with no stated-scope reader, up to the first tool call,
and up to the first generation calling a tool other than `plan` or `ask_user`, whose
arguments it does not hold; the report counts them and asks for a new corpus.

Each `plan` call is one row, but a second `plan` call in one generation, which the
planner refuses unread (`output.second_plans`), is not. A row stops at `lower`, the
call refused before admission on its first problem's code, or at `admission`, on
admission's code (`ok` for an admitted program). A recorded draft the replayed run
never reached, since it ended sooner, stops at `unreached`.

A lowered program admission refuses as `invalid_plan` is a lowering fault. `--corpus`
names a corpus `PINS` holds and gates the replay on it, over the drafts that replay
(every row but `unreplayable`): the run exits 1 when fewer drafts are admitted than
the pin holds or more are refused as `invalid_plan`, and 2 when another number of
drafts replays than the pin holds, as when a path names the wrong run. Without
`--corpus` the run only reports.

    uv run --package evals python -m evals.planner_entry.replay_drafts \\
        --records .results/<run 1> ... .results/<run 5> \\
        --recordings .results/recordings/<refresh> --corpus minimal-five-runs --arms <arm>

`--arms` names the arms the records were written under, `baseline` by default. A
record of schema 8 or later keeps the planner's own fields under their plain names,
one of schema 7 as `minimal_<name>` under any arm, and an earlier one as
`<arm>_<name>` (`_field`). A corpus is made by `run.py --live baseline --reps 1 --out
.results/<run>`, run once per run directory on one recording refresh (`refresh.py`),
whose directory `--recordings` names. `minimal-five-runs` is five live runs of the
served planner on one refresh, all written under one arm: three over every task and
two over 17 of them (`--only`). `SOURCES` names its run directories, its refresh
and its arm. A corpus made again holds other drafts and needs a new pin.

The report gives totals by stage and code, how many drafts replay, each draft that
diverged, and for each task the outcome of each record's first draft. `--json` writes
every row.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from common.apis.errors import LiveApisError
from google.genai import types
from harness.agents.planner.call import PlannerCall
from harness.pipeline.stated_scope import StatedScopeNotServedError, TextReading
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)

from evals.planner_entry.entry import TranslationCalls, quiet_logs, surface_key
from evals.planner_entry.minimal_entry import STATED_SCOPE_READ, minimal_entry
from evals.planner_entry.recordings import Task, cases_of, load_every_task, load_recording
from evals.planner_entry.run_types import EntrySettings, EntrySurface
from evals.planner_entry.validate import SCRIPTED_USAGE, ScriptedModel

# The arm whose records' drafts a replay reads unless told others (`arms.BASELINE`).
BASELINE = "baseline"
# The prefix of the record fields the served planner's entry writes
# (`minimal_entry.minimal_fields`, `minimal_entry.ToolLog`) in a record of
# `_FIXED_PREFIX_SCHEMA`, whatever the arm, and the schema from which they carry no
# prefix (`_field`).
_FIELDS = "minimal"
_FIXED_PREFIX_SCHEMA = 7
_PLAIN_SCHEMA = 8
# Where a draft stops when the replay cannot serve a tool call of its generation or an
# earlier one: the record holds no answer for it, or holds one for other arguments.
UNREPLAYABLE = "unreplayable"
DIVERGED = "diverged"
# Where the draft a raise the record holds cut off stops, with the raise.
RAISED = "raised"
# What the report says of drafts whose records keep no tool calls: they replay without
# the reads the live run made, so admission may answer otherwise than it did live.
UNKEPT = (
    "{drafts} drafts come from records keeping no tool calls or stated-scope reads: they"
    " replay up to their first tool call and with no stated-scope reader, so admission"
    " may answer them otherwise than it did live. Record a new corpus in the next live"
    " run (run.py --live baseline) and pin it."
)
# The translation every admitted plan is answered with: not compiled.
UNTRANSLATED = {
    "outcome": "invalid_input",
    "kind": "requirement_needs_repair",
    "reason": "the replay does not translate",
}


@dataclass(frozen=True)
class Pin:
    """A corpus's replay as last measured: drafts read, drafts admitted, and drafts
    refused as `invalid_plan`."""

    drafts: int
    admitted: int
    invalid_plan: int


@dataclass(frozen=True)
class Source:
    """Where a corpus lives: the run directories under `.results` that `--records`
    names, the recording refresh `--recordings` names, and the arm `--arms` names."""

    runs: tuple[str, ...]
    refresh: str
    arm: str


# The corpora a replay gates on. `minimal-five-runs` holds the 406 drafts the minimal
# planner sent in five live runs of the task set, each run's records in a
# directory of its own, replayed over the recordings those runs read. Its records keep
# no tool call and no stated-scope read, so 366 of them replay, with no stated-scope
# reader: the 40 others follow a tool call. A newer corpus keeps both.
PINS: Mapping[str, Pin] = {"minimal-five-runs": Pin(drafts=366, admitted=320, invalid_plan=22)}
SOURCES: Mapping[str, Source] = {
    "minimal-five-runs": Source(
        runs=("s6-m0-r1", "s6-m0-r2b", "s6-m0-r3", "s6-m0-rx4", "s6-m0-rx5"),
        refresh="2026-12-02",
        arm="m0",
    )
}


@dataclass(frozen=True)
class Replayed:
    """One draft's replay: where it stopped (`lower`, `admission`, `unreached`) and
    the codes it stopped on, `ok` for an admitted program. `calls_kept` says its
    record keeps the run's tool calls and stated-scope reads (`keeps_calls`)."""

    task: str
    run: str
    rep: int
    call: int
    stage: str
    codes: tuple[str, ...]
    calls_kept: bool = True


class _Recorded(ScriptedModel):
    """`validate.ScriptedModel` answering each generation with the parts `script`
    gives it. A request past the script's end stops the run (`ReplayStoppedError`),
    and `past_end` names its generation, counted from 1: the record holds no answer
    for it. A request once the replay has stopped (`halted`, why) stops the run
    too: no draft after a stop counts (`ReplayedTools`)."""

    def __init__(self, responses: Sequence[Sequence[types.Part]]) -> None:
        super().__init__()
        self.responses = [list(parts) for parts in responses]
        self.past_end: int | None = None
        self.halted: str | None = None

    async def _answer(self, index: int) -> Any:
        if self.halted is not None:
            raise ReplayStoppedError(self.halted)
        if index >= len(self.responses):
            self.past_end = index + 1
            raise ReplayStoppedError(f"the record holds no response for generation {index + 1}")
        parts = self.responses[index]
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=parts),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=SCRIPTED_USAGE,
        )


def _prefix(record: Mapping[str, Any]) -> str | None:
    """The prefix of the planner's own fields in `record`: none from record schema 8
    on, `minimal` at schema 7, the arm the record was written under before it."""
    schema = int(record.get("schema") or 0)
    if schema >= _PLAIN_SCHEMA:
        return None
    if schema >= _FIXED_PREFIX_SCHEMA:
        return _FIELDS
    return str(record.get("arm"))


def _field(record: Mapping[str, Any], name: str) -> str:
    """The key of the planner's own field `name` in `record` (`_prefix`)."""
    prefix = _prefix(record)
    return name if prefix is None else f"{prefix}_{name}"


def _own(record: Mapping[str, Any], name: str) -> list[Any]:
    """The planner's own record field `name` (`_field`)."""
    return list(record.get(_field(record, name)) or ())


def script(record: Mapping[str, Any]) -> tuple[list[list[types.Part]], int | None]:
    """The model's responses in `record`, one per generation, and the index of the
    first generation the record cannot script, `None` where it scripts every one.

    A record holding each response's calls (`responses`, `_field`, `minimal_entry.ToolLog`)
    is scripted as it holds them. An older one is scripted from the calls each
    generation made (`generations`): a `plan` call is the next recorded draft
    (`output.drafts`), an `ask_user` call its next recorded arguments (`output.asks`),
    and a generation that called nothing is text. It holds no other call's arguments,
    so a generation calling another tool, such as `get_skill`, or an `ask_user` call
    past the recorded arguments, ends its script. A record without generations made one `plan` call a
    generation."""
    held = _own(record, "responses")
    if held:
        return [
            [types.Part.from_function_call(name=c["name"], args=dict(c["args"])) for c in calls]
            or [types.Part.from_text(text="No call.")]
            for calls in held
        ], None
    output = record.get("output") or {}
    drafts: Iterator[Mapping[str, Any]] = iter(output.get("drafts") or ())
    asks: Iterator[Mapping[str, Any]] = iter(output.get("asks") or ())
    generations = _own(record, "generations") or [
        {"called": ["plan"]} for _ in output.get("drafts") or ()
    ]
    responses: list[list[types.Part]] = []
    for index, generation in enumerate(generations):
        parts: list[types.Part] = []
        for name in generation["called"]:
            held: Mapping[str, Any] | None = None
            if name == "plan":
                held = next(drafts, None)
            elif name == "ask_user":
                held = next(asks, None)
            if held is None:
                return responses, index
            args: Mapping[str, Any] = held
            parts.append(types.Part.from_function_call(name=name, args=dict(args)))
        responses.append(parts or [types.Part.from_text(text="No call.")])
    return responses, None


class ReplayStoppedError(RuntimeError):
    """A tool call the replay cannot serve as the record holds it: none recorded, or
    one recorded with other arguments, or a model request the record holds no response
    for. The replayed run stops on it. A door raises it as its own failure
    (`ReplayedTools`), so the planner never reads it as a fault of its own."""


class ReplayedTools:
    """The planner's tools, and its stated-scope reader (`read_stated_scope`),
    answering each call or read with the answer the record holds for it
    (`tool_calls`, `_field`, `minimal_entry.ToolLog`), verbatim: the next call recorded in
    the same generation, which must name the same tool and arguments. A call the
    record holds none for stops the run as `unreplayable`, and one it holds with
    another tool or arguments as `diverged` (`stopped`, with the generation it was
    made in); nothing is answered in its place. A recorded raise of
    `ToolSurfaceUnavailableError` by a tool, and of `LiveApisError` or
    `StatedScopeNotServedError` by the reader, is raised again; another recorded raise
    stops the run as `unreplayable`. `unconsumed` names the first generation whose
    recorded calls the run did not all make.

    A stop is raised as each door's own failure, which the planner answers as it
    answers one from the served door: a final `ToolSurfaceUnavailableError` from a
    tool, and `StatedScopeNotServedError` from the reader. The planner's own fault
    path, which ends a run `tool_failed` and logs it, stays for faults of the
    planner's. The model then answers no further request (`_Recorded.halted`), so the
    run ends at the generation it stopped in."""

    def __init__(self, calls: Sequence[Mapping[str, Any]], model: _Recorded) -> None:
        self._model = model
        self._calls: dict[int, deque[Mapping[str, Any]]] = {}
        for call in calls:
            self._calls.setdefault(int(call["generation"]), deque()).append(call)
        self.misses: list[str] = []
        self.stopped: tuple[str, int, str] | None = None

    async def list_tools(self) -> list[ToolSchema]:
        return []

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: Any = None,
    ) -> ToolCallResult:
        del on_progress
        try:
            return self._answered(op, dict(arguments))
        except ReplayStoppedError as exc:
            raise ToolSurfaceUnavailableError(str(exc), retryable=False) from exc

    def _answered(self, name: str, arguments: Mapping[str, object]) -> ToolCallResult:
        held, key = self._held(name, arguments)
        if "answer" in held:
            return ToolCallResult.model_validate(held["answer"])
        raised = held.get("raised") or {}
        if raised.get("type") == ToolSurfaceUnavailableError.__name__:
            raise ToolSurfaceUnavailableError(
                str(raised.get("message")), retryable=bool(raised.get("retryable"))
            )
        self._stop(UNREPLAYABLE, self._generation, f"{key} raised {raised.get('type')}")

    async def read_stated_scope(self, texts: Sequence[str]) -> Sequence[TextReading]:
        """The stated-scope reader (`harness.pipeline.stated_scope.StatedScopeReader`), each
        read served as a call of `minimal_entry.STATED_SCOPE_READ`."""
        try:
            return self._read(texts)
        except ReplayStoppedError as exc:
            raise StatedScopeNotServedError(str(exc)) from exc

    def _read(self, texts: Sequence[str]) -> Sequence[TextReading]:
        held, key = self._held(STATED_SCOPE_READ, {"texts": list(texts)})
        if "answer" in held:
            return [TextReading.model_validate(reading) for reading in held["answer"]]
        raised = held.get("raised") or {}
        apis = raised.get("live_apis")
        if isinstance(apis, Mapping):
            raise LiveApisError(
                status=apis.get("status"),
                code=apis.get("code"),
                retryable=bool(raised.get("retryable")),
            )
        if raised.get("type") == StatedScopeNotServedError.__name__:
            raise StatedScopeNotServedError(str(raised.get("message")))
        self._stop(UNREPLAYABLE, self._generation, f"{key} raised {raised.get('type')}")

    def unconsumed(self) -> int | None:
        """The first generation holding a recorded call the run did not make, `None`
        where it made every one."""
        return min((g for g, queue in self._calls.items() if queue), default=None)

    @property
    def _generation(self) -> int:
        return len(self._model.requests)

    def _held(self, name: str, arguments: Mapping[str, object]) -> tuple[Mapping[str, Any], str]:
        """The recorded call answering this call of `name`, and the call's key; stops
        the run where there is none or it differs."""
        if self.stopped is not None:
            raise ReplayStoppedError(self.stopped[2])
        generation = self._generation
        sent = json.loads(json.dumps(dict(arguments), default=str))
        key = surface_key(name, sent)
        queue = self._calls.get(generation)
        held = queue.popleft() if queue else None
        if held is None:
            self._stop(UNREPLAYABLE, generation, f"no recorded answer for {key}")
        if (held["tool"], held["arguments"]) != (name, sent):
            recorded = surface_key(str(held["tool"]), held["arguments"])
            self._stop(DIVERGED, generation, f"{key} where the record holds {recorded}")
        return held, key

    def _stop(self, stage: str, generation: int, why: str) -> NoReturn:
        self.stopped = (stage, generation, why)
        self._model.halted = why
        raise ReplayStoppedError(why)


async def untranslated(call: PlannerCall) -> dict[str, object]:
    """Translation as the replay runs it: not at all, the plan answered as not
    compiled (`UNTRANSLATED`)."""
    del call
    return dict(UNTRANSLATED)


def keeps_calls(record: Mapping[str, Any]) -> bool:
    """Whether `record` keeps its run's tool calls and stated-scope reads
    (`tool_calls`, `_field`, `minimal_entry.ToolLog`); one written before they were kept
    holds none."""
    return _field(record, "tool_calls") in record


def _draft_generations(record: Mapping[str, Any]) -> list[int]:
    """The generation, counted from 1, each recorded draft was sent in."""
    found: list[int] = []
    held = _own(record, "responses")
    called = (
        [[c["name"] for c in calls] for calls in held]
        if held
        else [g["called"] for g in _own(record, "generations")]
    )
    for number, names in enumerate(called, start=1):
        found += [number for name in names if name == "plan"]
    drafts = (record.get("output") or {}).get("drafts") or ()
    return found if called else list(range(1, len(drafts) + 1))


async def replay_record(
    task: Task,
    record: Mapping[str, Any],
    recording: Mapping[str, Any],
    *,
    translate: Callable[[PlannerCall], Awaitable[dict[str, object]]] = untranslated,
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Each recorded draft of `record` as the served planner, run again on the record's
    script, stops: its call's index in `output.drafts`, the stage and the codes. A draft
    sent in or after a generation the replay cannot serve stops at that stage
    (`unreplayable`, `diverged`, with why), and so does one sent in or after a
    generation whose recorded calls the run did not all make (`diverged`), or past
    the script's end (`unreplayable`). A run a recorded raise ended keeps the rows it
    reached, the draft the raise cut off stopping at `raised` where the record ended
    on the same raise, its type and first line, and at `diverged` on another. `translate`
    answers each plan admission records, `untranslated` unless a caller reads the plans
    as they land.

    The run reads through every door the served run reads through
    (`minimal_entry.DOORS`), each replaced here: the tools and the stated-scope reader
    by the record's calls (`ReplayedTools`), the model by its script, and translation
    by `translate`. A run recorded with no stated-scope reader replays with none, and
    so does a record keeping no tool calls (`keeps_calls`), which holds no reads."""
    responses, unscripted = script(record)
    model = _Recorded(responses)
    tools = ReplayedTools(_own(record, "tool_calls"), model)
    reads = keeps_calls(record) and bool(record.get(_field(record, "stated_scope")))
    run = await minimal_entry(
        task,
        recording,
        EntrySurface(tools=tools, translation=TranslationCalls({}, schemas=())),
        settings=EntrySettings(
            client=model.client,
            stated_scope=tools.read_stated_scope if reads else None,
        ),
        translate=translate,
    )
    stopped: tuple[str, int, str] | None = tools.stopped
    if stopped is None and unscripted is not None:
        stopped = (UNREPLAYABLE, unscripted + 1, "the record holds no arguments for the call")
    if stopped is None and model.past_end is not None:
        stopped = (UNREPLAYABLE, model.past_end, "the record holds no response past its end")
    # A run that ended on a raise keeps the rows it reached. The draft the raise cut
    # off stops at `raised` where the record ended on the same raise, its type and
    # first line, and at `diverged` on any other.
    ended = run.error.splitlines()[0] if run.error is not None and stopped is None else None
    recorded = str(record.get("error") or "").splitlines()[:1]
    cut: tuple[str, str] | None = None
    if ended is not None:
        cut = (
            (RAISED, ended)
            if recorded == [ended]
            else (DIVERGED, f"the replayed run raised {ended} where the record holds {recorded}")
        )
    left = tools.unconsumed()
    if left is not None and (stopped is None or left < stopped[1]):
        stopped = (DIVERGED, left, f"generation {left} made fewer calls than the record holds")
    drafts = (record.get("output") or {}).get("drafts") or ()
    sent_in = _draft_generations(record)
    proposals = list(run.fields.get("proposals") or ())
    output: Any = run.output or {}
    unread = set(output.get("second_plans") or ())
    rows: list[tuple[int, str, tuple[str, ...]]] = []
    for call in range(len(drafts)):
        if call in unread:
            continue
        if stopped is not None and call < len(sent_in) and sent_in[call] >= stopped[1]:
            rows.append((call, stopped[0], (stopped[2],)))
            continue
        proposal = proposals[call] if call < len(proposals) else None
        if proposal is None:
            rows.append((call, cut[0], (cut[1],)) if cut is not None else (call, "unreached", ()))
            cut = None
            continue
        stage = "admission" if proposal.get("args") else "lower"
        code = proposal.get("code") or ("ok" if proposal.get("outcome") == "ok" else None)
        rows.append((call, stage, (str(code or proposal.get("outcome")),)))
    return rows


async def replay(
    records: Sequence[Path],
    cases: Path,
    *,
    arms: frozenset[str] = frozenset({BASELINE}),
    only: frozenset[str] = frozenset(),
) -> list[Replayed]:
    """Every draft of `arms` in `records` (directories holding `records.jsonl`),
    replayed over the recordings under the case folders `cases`."""
    quiet_logs()
    tasks = {task.id: task for task in load_every_task()}
    found: list[Replayed] = []
    for directory in records:
        for line in (directory / "records.jsonl").read_text().splitlines():
            record = json.loads(line)
            task_id = record["task"]
            if record.get("arm") not in arms or (only and task_id not in only):
                continue
            task = tasks[task_id]
            recording = load_recording(task.recording_id, cases)
            kept = keeps_calls(record)
            found += [
                Replayed(task_id, directory.name, int(record["rep"]), call, stage, codes, kept)
                for call, stage, codes in await replay_record(task, record, recording)
            ]
    return found


def measured(rows: Sequence[Replayed]) -> Pin:
    """`rows` counted as a `Pin` counts them: every draft the record could replay,
    those stopping `unreplayable` left out."""
    rows = [row for row in rows if row.stage != UNREPLAYABLE]
    return Pin(
        drafts=len(rows),
        admitted=sum(row.stage == "admission" and row.codes == ("ok",) for row in rows),
        invalid_plan=sum("invalid_plan" in row.codes for row in rows),
    )


def gate(rows: Sequence[Replayed], pin: Pin) -> tuple[int, str]:
    """The exit status of a replay of `rows` against `pin`, and why: 2 for another
    number of drafts, 1 for fewer admitted or more `invalid_plan`, else 0."""
    found = measured(rows)
    if found.drafts != pin.drafts:
        return 2, f"read {found.drafts} drafts, the pin holds {pin.drafts}: another corpus"
    faults = []
    if found.admitted < pin.admitted:
        faults.append(f"admitted {found.admitted}, pinned {pin.admitted}")
    if found.invalid_plan > pin.invalid_plan:
        faults.append(f"invalid_plan {found.invalid_plan}, pinned {pin.invalid_plan}")
    if faults:
        return 1, "regression: " + "; ".join(faults)
    gains = found.admitted > pin.admitted or found.invalid_plan < pin.invalid_plan
    moved = f"; repin to {found}" if gains else ""
    return (
        0,
        f"admitted {found.admitted} of {found.drafts}, invalid_plan {found.invalid_plan}{moved}",
    )


def report(rows: Sequence[Replayed], *, lost: Sequence[str] = ()) -> str:
    """Totals by stage and code, the drafts left out as `unreplayable`, each draft
    that `diverged` with why, each listed task's first drafts, and how many drafts
    come from records keeping no tool calls (`UNKEPT`)."""
    stopped = {UNREPLAYABLE, DIVERGED}
    lines = [f"Drafts read: {len(rows)}"]
    by_code = Counter(
        row.stage if row.stage in stopped else f"{row.stage}:{code}"
        for row in rows
        for code in row.codes
    )
    lines += [f"  {count:4d}  {key}" for key, count in by_code.most_common()]
    lines.append(f"replayable: {measured(rows).drafts}")
    lines += [
        f"  diverged: {row.task} {row.run} call {row.call}: {row.codes[0]}"
        for row in rows
        if row.stage == DIVERGED
    ]
    invalid = [row for row in rows if "invalid_plan" in row.codes]
    lines.append(f"admitted: {measured(rows).admitted}")
    lines.append(f"invalid_plan: {len(invalid)}")
    lines += [f"  {row.task} {row.run} call {row.call}" for row in invalid]
    for task_id in lost:
        firsts = [row for row in rows if row.task == task_id and row.call == 0]
        outcomes = Counter(f"{row.stage}:{','.join(row.codes)}" for row in firsts)
        lines.append(f"first drafts, {task_id}: {dict(outcomes)}")
    unkept = sum(not row.calls_kept for row in rows)
    if unkept:
        lines.append(UNKEPT.format(drafts=unkept))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=[BASELINE], help="arms whose drafts to read")
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--lost", nargs="*", default=(), help="tasks whose first drafts to list")
    parser.add_argument("--json", type=Path, help="write every row here")
    parser.add_argument("--corpus", choices=sorted(PINS), help="gate on this corpus's pin")
    options = parser.parse_args(argv)
    rows = asyncio.run(
        replay(
            options.records,
            cases_of(options.recordings),
            arms=frozenset(options.arms),
            only=frozenset(options.only),
        )
    )
    print(report(rows, lost=options.lost))
    if options.json is not None:
        options.json.write_text(json.dumps([row.__dict__ for row in rows], indent=1))
    if options.corpus is None:
        return 0
    status, why = gate(rows, PINS[options.corpus])
    print(f"{options.corpus}: {why}")
    return status


if __name__ == "__main__":
    sys.exit(main())
