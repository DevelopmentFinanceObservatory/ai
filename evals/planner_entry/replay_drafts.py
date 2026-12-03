"""Replay an eval run's recorded minimal-planner drafts through lowering and admission.

Each `plan` call a record of the `minimal` arm holds (`output.drafts`), less those
handing back a new question and the second calls of a generation the planner refused
unread (`output.second_plans`), is parsed as a draft (`planner.draft.Draft`), lowered
as the minimal planner lowers it, the fix of each problem the server settles alone
applied first
(`planner.minimal.agent.lower_settling`), and sent to `propose_plan`'s admission
(`planner.tools.propose_reading_sources`) on the state the task's recording opens, as
the `minimal` entry opens it (`minimal_entry.minimal_entry`). No model is called. Translation
does not run. A read no reading serves that states no years takes them from the
requirement of the same id in the record's own proposals, since Search is not called;
one with none there is counted as `years_from_search` and not lowered.

A lowered program admission refuses as `invalid_plan` is a lowering fault. `--corpus`
names a corpus `PINS` holds and gates the replay on it: the run exits 1 when fewer
drafts are admitted than the pin holds or more are refused as `invalid_plan`, and 2
when the records hold another number of drafts than the pin, as when a path names
the wrong run. Without `--corpus` the run only reports.

    uv run --package harness python evals/planner_entry/replay_drafts.py \\
        --records .results/<run 1> ... .results/<run 5> \\
        --recordings .results/recordings/<refresh> --corpus minimal-five-runs

`--arms` names the arm the records were written under, `minimal` by default. A corpus is
made by `run.py --live minimal --reps 1 --out .results/<run>`, run once per run
directory on one recording refresh (`refresh.py`), whose directory `--recordings`
names. `minimal-five-runs` is three such runs over every task and two over 17 of them
(`--only`); a corpus made again holds other drafts, so it is pinned anew.

The report gives, per draft, the stage it stopped at and the code (`ok` for an
admitted program), totals by stage and code, and for each task the outcome of each
record's first draft. `--json` writes every row.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from entry import (
    RecordedResolver,
    RecordedSurface,
    Task,
    load_every_task,
    load_recording,
    orchestrator_state,
    quiet_logs,
)
from harness.conversation import current_user_message
from harness.graph.planning import plan_start
from harness.graph.state import ORCHESTRATOR_PENDING_KEY, ORCHESTRATOR_SPECS_KEY, pending_action
from harness.settings import Settings
from harness.studio_state import ConversationState
from harness.turn import transcript
from harness.turn.node import Next, NodeCtx, StopScope, TurnKey
from harness.turn.transcript import Transcript
from harness.turn_budget import TurnBudget, current_turn_budget
from planner.draft import SESSION_STEPS_KEY, Draft, Readings, note_step, session_steps
from planner.minimal.agent import (
    DraftCall,
    lower_settling,
    note_answer,
    on_record,
    open_first_draft,
    takes_searched_years,
    with_window,
)
from planner.plan import Plan, current_earlier_block, current_recorded_identity
from planner.tools import propose_reading_sources
from pydantic import ValidationError
from submission.service import Proposal
from translator.discovery import resolving_once

_PRINCIPAL = "eval"
# The arm whose records hold the minimal planner's drafts (`arms.MINIMAL`).
MINIMAL = "minimal"
# Whether each refused program and admission's answer are printed to stderr.
DETAIL = False


@dataclass(frozen=True)
class Pin:
    """A corpus's replay as last measured: drafts read, drafts admitted, and drafts
    refused as `invalid_plan`."""

    drafts: int
    admitted: int
    invalid_plan: int


# The corpora a replay gates on. `minimal-five-runs` holds the 406 drafts the minimal
# planner sent in five live runs of the task set, each run's records in a
# directory of its own, replayed over the recordings those runs read.
PINS: Mapping[str, Pin] = {"minimal-five-runs": Pin(drafts=406, admitted=324, invalid_plan=22)}


@dataclass(frozen=True)
class Replayed:
    """One draft's replay: where it stopped (`parse`, `years`, `lower`, `admission`)
    and the codes it stopped on, `ok` for an admitted program."""

    task: str
    run: str
    rep: int
    call: int
    stage: str
    codes: tuple[str, ...]


async def opened_state(task: Task, recording: Mapping[str, Any]) -> dict[str, Any]:
    """The session state the `minimal` entry opens `task` on, from its recording."""
    resolver = RecordedResolver(recording["searches"])
    state = await orchestrator_state(task, resolver)
    action = pending_action(state)
    state.pop(ORCHESTRATOR_PENDING_KEY, None)
    assert action is not None and action.kind == "plan", f"{task.id}: plan recorded {action}"
    ctx = NodeCtx[Any](
        key=TurnKey(_PRINCIPAL, f"eval-{task.id}", 1),
        inputs={"message": task.question},
        state=state,
        transcript=Transcript([transcript.user_message(task.question)]),
        emit=lambda event: None,
        stop=StopScope(),
    )
    opened = await plan_start.run(ctx, action.model_dump(mode="json"))
    assert isinstance(opened, Next)
    return json.loads(json.dumps(ctx.state, allow_nan=False))


def recorded_years(record: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """The period of each read requirement the record's proposals lowered, by id."""
    found: dict[str, tuple[int, int]] = {}
    for proposal in record.get("proposals") or ():
        if proposal is None:
            continue
        for requirement in (proposal.get("args") or {}).get("evidence_requirements") or ():
            period = requirement.get("period")
            if requirement.get("kind") == "dataset" and isinstance(period, Mapping):
                found[requirement["id"]] = (int(period["start"]), int(period["end"]))
    return found


def with_recorded_years(draft: Draft, years: Mapping[str, tuple[int, int]]) -> Draft | None:
    """`draft` with each unpinned read stating no years given those the record
    lowered it with, or `None` when the record holds none for one."""
    steps = []
    for step in draft.steps:
        if not takes_searched_years(step):
            steps.append(step)
            continue
        if step.id not in years:
            return None
        steps.append(with_window(step, years[step.id]))
    return draft.model_copy(update={"steps": tuple(steps)})


async def replay_draft(
    args: Mapping[str, Any],
    *,
    state: dict[str, Any],
    recording: Mapping[str, Any],
    years: Mapping[str, tuple[int, int]],
    prior_plan: Plan | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Where one `plan` call's arguments stop, and on which codes. On an amendment,
    `prior_plan` is the plan the user changed: the entry is opened as an amending one,
    and the program goes as a patch of that plan (`on_record`), as the minimal planner
    sends it."""
    try:
        draft = Draft.model_validate({k: v for k, v in args.items() if k != "new_question"})
    except ValidationError as exc:
        return "parse", tuple(sorted({str(e["type"]) for e in exc.errors()}))
    filled = with_recorded_years(draft, years)
    if filled is None:
        return "years", ("years_from_search",)
    open_first_draft(state, amending=prior_plan is not None)
    lowered, _ = lower_settling(filled, Readings.from_state(state))
    if not isinstance(lowered, Proposal):
        return "lower", tuple(problem["code"] for problem in lowered)
    arguments = on_record(lowered, state, prior_plan=prior_plan)
    if isinstance(arguments, list):
        return "lower", tuple(problem["code"] for problem in arguments)
    answer = await propose_reading_sources(
        DraftCall(state),
        arguments,
        surface=RecordedSurface(recording["tools"]),
        stated_scope=None,
    )
    if answer.get("outcome") == "ok":
        return "admission", ("ok",)
    if DETAIL:
        print(json.dumps(arguments), "\n  ->", json.dumps(answer), file=sys.stderr)
    return "admission", (str(answer.get("code") or answer.get("outcome")),)


async def replay(
    records: Sequence[Path],
    recordings: Path,
    *,
    arms: frozenset[str] = frozenset({MINIMAL}),
    only: frozenset[str] = frozenset(),
) -> list[Replayed]:
    """Every draft of `arms` in `records` (directories holding `records.jsonl`), replayed."""
    quiet_logs()
    tasks = {task.id: task for task in load_every_task()}
    opened: dict[str, dict[str, Any]] = {}
    found: list[Replayed] = []
    for directory in records:
        for line in (directory / "records.jsonl").read_text().splitlines():
            record = json.loads(line)
            task_id = record["task"]
            if record.get("arm") not in arms or (only and task_id not in only):
                continue
            task = tasks[task_id]
            recording = load_recording(task.recording_id, recordings)
            if task_id not in opened:
                opened[task_id] = await opened_state(task, recording)
            output = record.get("output") or {}
            unread = set(output.get("second_plans") or ())
            resumes = output.get("resumes") or ()
            for call, args in enumerate(output.get("drafts") or ()):
                if args.get("new_question") or call in unread:
                    continue
                state = copy.deepcopy(opened[task_id])
                resumed = [resume for resume in resumes if resume["from_draft"] <= call]
                if resumed:
                    resume_on(state, resumed[-1])
                found.append(
                    Replayed(
                        task_id,
                        directory.name,
                        int(record["rep"]),
                        call,
                        *await replay_in_entry(
                            task, state, args, recording, years=recorded_years(record)
                        ),
                    )
                )
    return found


def resume_on(state: dict[str, Any], resume: Mapping[str, Any]) -> None:
    """Put the ask a resumed run answered, and the user's answer, into `state`, as the
    entry held them when the run resumed (`MinimalRun.resumes`): the session steps
    noted before it, the ask among them, then the answer (`note_answer`)."""
    for step in session_steps({SESSION_STEPS_KEY: resume["steps"]}):
        note_step(state, step)
    note_answer(state, resume["answer"])


async def replay_in_entry(
    task: Task,
    state: dict[str, Any],
    args: Mapping[str, Any],
    recording: Mapping[str, Any],
    *,
    years: Mapping[str, tuple[int, int]],
) -> tuple[str, tuple[str, ...]]:
    """`replay_draft` on `state`, as `opened_state` opens it, under the context the
    `minimal` entry runs its planner in: a fresh turn budget, the turn's recorded
    identities, the blocks earlier turns stored, and the user's words."""
    conversation = ConversationState(conversation_id=f"eval-{task.id}")
    conversation.turn_specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
    budget = current_turn_budget.set(TurnBudget.from_settings(Settings()))
    identities = current_recorded_identity.set(conversation.recorded_identity)
    blocks = current_earlier_block.set(conversation.earlier_block)
    words = current_user_message.set(task.question if task.user_message_searched else None)
    try:
        with resolving_once(state):
            return await replay_draft(
                args,
                state=state,
                recording=recording,
                years=years,
                prior_plan=None
                if task.amendment is None
                else Plan.model_validate(task.amendment.prior_plan),
            )
    finally:
        current_user_message.reset(words)
        current_earlier_block.reset(blocks)
        current_recorded_identity.reset(identities)
        current_turn_budget.reset(budget)


def measured(rows: Sequence[Replayed]) -> Pin:
    """`rows` counted as a `Pin` counts them."""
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
    """Totals by stage and code, and each listed task's first drafts."""
    lines = [f"Drafts replayed: {len(rows)}"]
    by_code = Counter(f"{row.stage}:{code}" for row in rows for code in row.codes)
    lines += [f"  {count:4d}  {key}" for key, count in by_code.most_common()]
    invalid = [row for row in rows if "invalid_plan" in row.codes]
    lines.append(f"admitted: {measured(rows).admitted}")
    lines.append(f"invalid_plan: {len(invalid)}")
    lines += [f"  {row.task} {row.run} call {row.call}" for row in invalid]
    for task_id in lost:
        firsts = [row for row in rows if row.task == task_id and row.call == 0]
        outcomes = Counter(f"{row.stage}:{','.join(row.codes)}" for row in firsts)
        lines.append(f"first drafts, {task_id}: {dict(outcomes)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=[MINIMAL], help="arms whose drafts to read")
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--lost", nargs="*", default=(), help="tasks whose first drafts to list")
    parser.add_argument("--json", type=Path, help="write every row here")
    parser.add_argument("--detail", action="store_true", help="print each refusal")
    parser.add_argument("--corpus", choices=sorted(PINS), help="gate on this corpus's pin")
    options = parser.parse_args(argv)
    global DETAIL  # noqa: PLW0603 -- a flag the CLI sets once
    DETAIL = options.detail
    rows = asyncio.run(
        replay(
            options.records,
            options.recordings,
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
