"""The planner-entry eval's modules (`evals/planner_entry`), loaded from their
files, and the scripted `minimal` entry runs the planner tests drive through them."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from harness.agents.planner.draft.model import Readings
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal

EVAL_DIR = Path(__file__).resolve().parents[4] / "evals" / "planner_entry"


def load(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


# `entry` imports these by name, and `validate`, `minimal_entry` and `replay_drafts`
# import `entry`.
load("attribution")
load("cells")
load("live_surface")
load("score_result")
load("house_policy")
entry = load("entry")
validate = load("validate")
minimal_entry = load("minimal_entry")
replay_drafts = load("replay_drafts")
summarise = load("summarise")
attribution = sys.modules["attribution"]
live_surface = sys.modules["live_surface"]

MALAWI = "rank-top-donors-malawi"
MALAWI_SPEC = "spec_5620a71d7e0ecac900dda6ef6fb85124"
# The program the task's reference payload projects to (`harness.agents.planner.draft.model.project`).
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
    task = next(task for task in entry.load_every_task() if task.id == task_id)
    recording = entry.load_recording(task.recording_id)
    surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    if tools is not None:
        surface = entry.EntrySurface(
            tools=tools(surface.tools, recording), translation=surface.translation
        )
    if watched:
        surface = entry.EntrySurface(
            tools=surface.tools, translation=live_surface.FaultWatch(surface.translation)
        )
    model = validate.ScriptedModel(script)
    settings = entry.EntrySettings(client=model.client)
    if timeout_s is not None:
        settings = dataclasses.replace(settings, timeout_s=timeout_s)
    run = await minimal_entry.minimal_entry(task, recording, surface, settings=settings)
    assert run.error is None, run.error
    return run, model


async def base_program(task_id: str) -> dict[str, Any]:
    """The program the reference payload of `task_id`'s base task projects to."""
    task = next(task for task in entry.load_every_task() if task.id == task_id)
    base = next(t for t in entry.load_tasks() if t.id == task.recording_id)
    payload = validate.task_payloads(base)[0]
    admitted = await validate.accepted_run(base, entry.load_recording(base.id), payload)
    draft = project(Proposal(**payload.body), Readings.from_state(admitted.state))
    return draft.model_dump(mode="json", by_alias=True, exclude_defaults=True)


TASKS = entry.load_tasks()

# Stored plans with no program, one for each of the eval's payloads
# (`legacy_compiled_plans.json`), as open conversations hold them.
LEGACY_PLANS = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "legacy_compiled_plans.json").read_text()
)
# Each task as the fixture's capture proposed it: a plan-change amendment as the
# first turn its re-draft is proposed in (`entry.plan_change_task`).
_LEGACY_VIEWS = {
    task.id: task
    for task in [
        *TASKS,
        *(
            entry.plan_change_task(amendment)
            for amendment in entry.load_amendment_tasks(tasks=TASKS)
            if amendment.amendment is not None and not amendment.amendment.asks_new
        ),
    ]
}
