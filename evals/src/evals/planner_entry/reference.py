"""Run each task's correct plans once on dev and store what they compute.

For each task, its reference payload and each alternative (`validate.task_payloads`)
are proposed through the served planner's plan pipeline
(`validate.accepted_run`), the searches replayed from the task's recording and the
planner's own tool calls made on dev (`live_surface.LiveSurface`), as a live arm's
are. Production's translation then runs on the accepted plan over dev too, so the
plan's sources are found and its definitions registered by the same in-process
data-mcp that runs it. The plan is approved and run on dev (`score_result.execute_plan`), and its
terminal tables, the labels of the datasets it reads, and the hashes of its plan
and workflow are stored in the task's case folder as `reference.json`
(`score_result.ReferenceFile`).
A payload that does not translate or run is stored with the reason, and scores
nothing. A plan-change amendment's reference is its re-draft, proposed as a first
draft of its base task (`entry.plan_change_task`) and stored under the amendment's id.

Dev's data moves with each graph release, so a reference holds for the release it
was recorded on; record again before a run that compares against an older one.
`refresh.py` records the searches and the references of one day together into a
dated set, which `run.py --live --recordings` reads; `--recordings DIR` here reads
that set's searches and its re-pinned payloads (`<set>/payloads/`, where it holds a
task's) and writes into its case folders (`<set>/cases/`).

Needs dev's dfo-apis behind `just apis-proxy` at `DFO_APIS_URL`
(`http://localhost:8083` by default); it refuses to start, and stops mid-run, when
the proxy does not answer.

    uv run --package evals python -m evals.planner_entry.reference --only share-health-oda-kenya
    uv run --package evals python -m evals.planner_entry.reference --all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

from harness.plan.model.plan import plan_revision
from harness.plan.state.held_plan import load_plan

from evals.planner_entry.entry import RecordedSurface, quiet_logs
from evals.planner_entry.house_policy import (
    SearchWatch,
    Texts,
    departures,
    plan_sources,
    read_texts,
    words_of,
)
from evals.planner_entry.live_surface import (
    DevApisUnavailableError,
    LiveSurface,
    apis_url,
    open_live_surface,
)
from evals.planner_entry.recordings import (
    EVAL_DIR,
    Alternative,
    Task,
    cases_of,
    load_amendment_tasks,
    load_recording,
    load_tasks,
    plan_change_task,
)
from evals.planner_entry.score_result import (
    Reference,
    ReferenceFile,
    RunFailure,
    Tolerance,
    execute_plan,
    match_result,
    now_text,
    workflow_revision,
)
from evals.planner_entry.validate import Payload, accepted_run, task_payloads

PAYLOADS_DIR = "payloads"


def planner_surface(live: LiveSurface) -> RecordedSurface:
    """A recorded surface with nothing recorded, so every call goes to `live`."""

    async def call(op: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        return (await live.call_tool(op=op, arguments=arguments)).model_dump(mode="json")

    return RecordedSurface({}, live=call)


def refusal(calls: Sequence[Mapping[str, Any]]) -> str:
    answers = [call.get("response") or {} for call in calls]
    answer = next((a for a in reversed(answers) if isinstance(a, Mapping) and "outcome" in a), {})
    return f"{answer.get('outcome')}: {answer.get('code')}: {str(answer.get('message'))[:300]}"


class _Revisions(TypedDict):
    """The revisions a `Reference` of an accepted plan names."""

    plan_revision: str
    workflow_revision: str


async def reference_of(  # noqa: PLR0911 -- one failure per stage a reference can fail at
    task: Task,
    payload: Payload,
    *,
    live: LiveSurface,
    recording: Mapping[str, Any],
    texts: Texts,
) -> Reference:
    """A plan reading a choice that departs from Search's default with no licence is a failure, and
    is not run.
    """
    # Translation's discovery keeps no block for a source it found, and the policy check needs them.
    watch = SearchWatch(live)
    run = await accepted_run(
        task,
        recording,
        payload,
        watch,
        timeout_s=600.0,
        surface=planner_surface(live),
    )
    live.watchdog.raise_if_down()
    if run.error is not None:
        return Reference(label=payload.label, failure=run.error.splitlines()[0])
    if run.plan is None:
        return Reference(label=payload.label, failure=f"plan {refusal(run.calls)}")
    answer = run.translation or {}
    if answer.get("outcome") != "ok":
        reason = answer.get("reason") or answer.get("message") or answer.get("code")
        return Reference(
            label=payload.label,
            failure=f"translation {answer.get('outcome')}: {str(reason)[:300]}",
        )
    plan = load_plan(run.state)
    if plan is None or plan.workflow is None:
        return Reference(label=payload.label, failure="the accepted plan carries no workflow")
    revisions = _Revisions(
        plan_revision=plan_revision(plan), workflow_revision=workflow_revision(plan.workflow)
    )
    read = dict.fromkeys(binding.spec_id for binding in plan.workflow.evidence_bindings)
    if departed := departures(plan_sources(run.state, read, watch.blocks), texts, task.picks):
        return Reference(
            label=payload.label,
            failure="departs from house policy: " + "; ".join(d.line() for d in departed),
            **revisions,
        )
    executed = await execute_plan(plan, live=live)
    if isinstance(executed, RunFailure):
        return Reference(label=payload.label, failure=executed.reason, **revisions)
    return Reference(label=payload.label, result=executed, **revisions)


async def record_task(
    task: Task,
    *,
    live: LiveSurface,
    tolerance: Tolerance,
    texts: Texts,
    root: Path = EVAL_DIR,
    refused: Mapping[str, str] | None = None,
) -> ReferenceFile:
    """A payload `refused` names, by label, is stored as failed with the reason given, and not run."""
    recording = load_recording(task.recording_id, cases_of(root))
    refused = refused or {}
    references = [
        Reference(label=payload.label, failure=refused[payload.label])
        if payload.label in refused
        else await reference_of(task, payload, live=live, recording=recording, texts=texts)
        for payload in task_payloads(task)
    ]
    return ReferenceFile(
        task_id=task.id, recorded_at=now_text(), tolerance=tolerance, references=tuple(references)
    )


def set_payloads(task: Task, root: Path) -> Task:
    path = root / PAYLOADS_DIR / f"{task.id}.json"
    if not path.exists():
        return task
    body = json.loads(path.read_text(encoding="utf-8"))
    return task.model_copy(
        update={
            "reference_payload": body["reference_payload"],
            "alternative_payloads": [
                Alternative.model_validate(alt) for alt in body.get("alternative_payloads") or ()
            ],
        }
    )


def agreement(stored: ReferenceFile) -> list[str]:
    """A task's correct plans should compute the same figures, so a pair that differs is worth
    reading.
    """
    ran = [reference for reference in stored.references if reference.result is not None]
    lines = []
    for reference in ran if len(ran) > 1 else []:
        assert reference.result is not None
        others = stored.model_copy(
            update={"references": tuple(other for other in ran if other is not reference)}
        )
        found = match_result(reference.result, others)
        lines.append(
            f"{reference.label} matches {found.matched}"
            if found.passed
            else f"{reference.label} matches no other: "
            + "; ".join(f"{m.code.value} ({m.reference}): {m.detail}" for m in found.mismatches)
        )
    return lines


async def record(
    tasks: Sequence[Task],
    *,
    trust_listener: bool,
    root: Path = EVAL_DIR,
    words: Mapping[str, Sequence[str]] | None = None,
) -> int:
    """Answers 1 when any reference failed to translate or run."""
    async with open_live_surface(trust_listener=trust_listener) as live:
        return await record_on(tasks, live=live, root=root, words=words)


async def record_on(
    tasks: Sequence[Task],
    *,
    live: LiveSurface,
    root: Path,
    concurrency: int = 1,
    words: Mapping[str, Sequence[str]] | None = None,
    refused: Mapping[str, Mapping[str, str]] | None = None,
) -> int:
    """`words` and `refused` are by task id. A task not in `words` uses its question and brief."""
    gate = asyncio.Semaphore(concurrency)
    failed = 0

    async def one(task: Task) -> None:
        nonlocal failed
        async with gate:
            started = time.perf_counter()
            try:
                read = await read_texts(
                    (words or {}).get(task.id) or words_of(task), base_url=apis_url()
                )
                stored = await record_task(
                    task,
                    live=live,
                    tolerance=Tolerance(),
                    texts=read,
                    root=root,
                    refused=(refused or {}).get(task.id),
                )
            except DevApisUnavailableError:
                raise
            except Exception as exc:
                # One task's crash is that task's failure, not the run's.
                failed += 1
                print(f"{task.id}  FAIL  {type(exc).__name__}: {exc}", flush=True)
                return
            path = stored.save(cases_of(root))
        lines = [f"{task.id}  {time.perf_counter() - started:.0f}s  {path}"]
        for reference in stored.references:
            if reference.result is None:
                failed += 1
                lines.append(f"  FAIL  {reference.label}: {reference.failure}")
                continue
            shape = ", ".join(
                f"{table.step} {len(table.rows)} rows {'/'.join(table.periods) or '-'}"
                for table in reference.result.tables
            )
            lines.append(f"  ok    {reference.label}: {list(reference.result.datasets)}; {shape}")
        lines += [f"  {line}" for line in agreement(stored)]
        print("\n".join(lines), flush=True)

    await asyncio.gather(*(one(task) for task in tasks))
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--only", help="comma-separated task ids")
    chosen.add_argument(
        "--all", action="store_true", help="every first-turn task and plan-change amendment"
    )
    parser.add_argument(
        "--trust-listener",
        action="store_true",
        help="read a dfo-apis at DFO_APIS_URL that is not a gcloud proxy to dev",
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        help="a dated set `refresh.py` wrote: replay its searches, write its references",
    )
    args = parser.parse_args(argv)
    quiet_logs()
    first_turns = load_tasks()
    changes = [
        task
        for task in load_amendment_tasks(tasks=first_turns)
        if task.amendment is not None and not task.amendment.asks_new
    ]
    # A re-draft is proposed as a first draft, so its task lacks the change the user typed.
    words = {task.id: words_of(task) for task in changes}
    # A refusal task is scored on its ending, which needs no result to compare with.
    tasks = [
        *(task for task in first_turns if task.first_proposal_refusal is None),
        *(plan_change_task(task) for task in changes),
    ]
    if args.only:
        wanted = args.only.split(",")
        by_id = {task.id: task for task in tasks}
        if missing := [name for name in wanted if name not in by_id]:
            raise SystemExit(f"unknown task ids {missing}")
        tasks = [by_id[name] for name in wanted]
    if args.recordings is None:
        return asyncio.run(record(tasks, trust_listener=args.trust_listener, words=words))
    return asyncio.run(
        record(
            [set_payloads(task, args.recordings) for task in tasks],
            trust_listener=args.trust_listener,
            root=args.recordings,
            words=words,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
