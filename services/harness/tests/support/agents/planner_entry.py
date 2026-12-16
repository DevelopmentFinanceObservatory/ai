"""The scripted `minimal` entry runs the planner tests drive through the planner-entry
eval (`evals.planner_entry`), and the task, plan and program constants they share."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from evals.planner_entry import entry, live_surface, minimal_entry, recordings, run_types, validate
from harness.agents.planner.draft.model import Readings
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal

# A test replaying a planner-entry recording that holds version 1 search envelopes,
# which `evals.planner_entry.entry.RecordedResolver` refuses until a live re-record
# stores route 4 answers.
RERECORD = pytest.mark.xfail(strict=True, reason="re-record on v2")

MALAWI = "rank-top-donors-malawi"
MALAWI_SPEC = "spec_b16c3fbe185ba76021df55396f190946"
# The program the task's reference payload projects to (`harness.agents.planner.draft.project`).
MALAWI_PROGRAM = {
    "steps": [
        {"id": "oda", "op": "read", "spec": MALAWI_SPEC, "to": "2024"},
        {"id": "top_donors", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]},
    ]
}


async def run_minimal(
    script: Sequence[Sequence[tuple[str, dict[str, Any]]]],
    *,
    task_id: str = MALAWI,
    tools: Any = None,
    watched: bool = False,
    timeout_s: float | None = None,
) -> tuple[Any, Any]:
    """The `minimal` entry's run of `task_id` on `script`, and the scripted model.
    `watched` serves translation through a fault watch (`live_surface.FaultWatch`),
    as a run against dev does."""
    entry.quiet_logs()
    task = next(task for task in recordings.load_every_task() if task.id == task_id)
    recording = recordings.load_recording(task.recording_id)
    surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    if tools is not None:
        surface = run_types.EntrySurface(
            tools=tools(surface.tools, recording), translation=surface.translation
        )
    if watched:
        surface = run_types.EntrySurface(
            tools=surface.tools, translation=live_surface.FaultWatch(surface.translation)
        )
    model = validate.ScriptedModel(script)
    settings = run_types.EntrySettings(client=model.client)
    if timeout_s is not None:
        settings = dataclasses.replace(settings, timeout_s=timeout_s)
    run = await minimal_entry.minimal_entry(task, recording, surface, settings=settings)
    assert run.error is None, run.error
    return run, model


async def base_program(task_id: str) -> dict[str, Any]:
    """The program the reference payload of `task_id`'s base task projects to."""
    task = next(task for task in recordings.load_every_task() if task.id == task_id)
    base = next(t for t in recordings.load_tasks() if t.id == task.recording_id)
    payload = validate.task_payloads(base)[0]
    admitted = await validate.accepted_run(base, recordings.load_recording(base.id), payload)
    draft = project(Proposal(**payload.body), Readings.from_state(admitted.state))
    return draft.model_dump(mode="json", by_alias=True, exclude_defaults=True)


TASKS = recordings.load_tasks()

# Stored plans with no program, one for each of the eval's payloads
# (`legacy_compiled_plans.json`), as open conversations hold them.
LEGACY_PLANS = json.loads(
    (
        Path(__file__).resolve().parents[2] / "fixtures" / "plan" / "legacy_compiled_plans.json"
    ).read_text()
)
# Each task as the fixture's capture proposed it: a plan-change amendment as the
# first turn its re-draft is proposed in (`evals.planner_entry.recordings.plan_change_task`).
_LEGACY_VIEWS = {
    task.id: task
    for task in [
        *TASKS,
        *(
            recordings.plan_change_task(amendment)
            for amendment in recordings.load_amendment_tasks(tasks=TASKS)
            if amendment.amendment is not None and not amendment.amendment.asks_new
        ),
    ]
}


# The eval recorder (`evals.planner_entry.record.RecordingResolver`) and its replay
# (`evals.planner_entry.entry.RecordedSearch`) digest a search with no route 6 definition of
# its parts, so admission holds no definition of the all-years Malawi pin, leaves it unmoved,
# and translation searches the program's words, which the recording does not hold.
MALAWI_PIN_UNMOVED = pytest.mark.xfail(
    strict=True,
    reason=(
        "rank-top-donors-malawi: recorded searches carry no route 6 definition, so admission "
        "leaves the all-years pin unmoved and translation searches words the recording lacks"
    ),
)
