"""The X1 gate's frozen task lists and the cases a stage runs.

`cases/sets.json` holds the 75 scored planner_entry tasks with the convention axes
each question leaves open, the 16 dropped for leaving all three open, and the five
dropped tasks the cost pilot runs. `cases/no_harm.yaml` holds the 22 no-harm cases;
the eight that share a planner_entry task's id and question are run once, as the
main task, and scored both ways. `cases/key_figures.json` is the key the main tasks
are scored against (`KEY_FIGURES`), as `build_key_figures.py` writes it, and
`cases/key_waivers.json` (`KEY_WAIVERS`) the waivers every rebuild of it takes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent.parent
TASKS_DIR = HERE.parent / "planner_entry" / "tasks"
KEY_FIGURES = HERE / "cases" / "key_figures.json"
KEY_WAIVERS = HERE / "cases" / "key_waivers.json"


@dataclass(frozen=True)
class Sets:
    main: dict[str, list[str]]
    dropped: list[str]
    pilot: list[str]


@dataclass(frozen=True)
class Case:
    """One question a stage runs: `main` for a scored task (which may also be a
    no-harm case, `no_harm` set), `no_harm` for a no-harm case alone, `pilot`."""

    id: str
    question: str
    set: str
    derived_steps: int
    no_harm: bool = False


def load_sets(path: Path = HERE / "cases" / "sets.json") -> Sets:
    data = json.loads(path.read_text())
    return Sets(main=data["main"], dropped=data["dropped"], pilot=data["pilot"])


def load_no_harm(path: Path = HERE / "cases" / "no_harm.yaml") -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text())["cases"]


def load_task(task_id: str) -> dict[str, Any]:
    return json.loads((TASKS_DIR / f"{task_id}.json").read_text())


def derived_steps(task: dict[str, Any]) -> int:
    """The reference plan's requirements that compute rather than read."""
    return sum(
        1 for r in task["reference_payload"]["evidence_requirements"] if r["kind"] != "dataset"
    )


def run_list(sets: Sets, no_harm: list[dict[str, Any]]) -> list[Case]:
    """Every case a stage runs on one arm: the 75 main tasks, then each no-harm case
    no main task already asks."""
    harm = {case["id"]: case for case in no_harm}
    cases = []
    for task_id in sets.main:
        task = load_task(task_id)
        if task_id in harm and harm[task_id]["question"] != task["question"]:
            raise ValueError(f"{task_id}: the no-harm case asks another question than the task")
        cases.append(Case(task_id, task["question"], "main", derived_steps(task), task_id in harm))
    cases += [
        Case(case["id"], case["question"], "no_harm", 0, True)
        for case in no_harm
        if case["id"] not in sets.main
    ]
    return cases


def pilot_list(sets: Sets) -> list[Case]:
    """The cost pilot's cases: dropped tasks, outside the 75 and the 22."""
    return [
        Case(task_id, (task := load_task(task_id))["question"], "pilot", derived_steps(task))
        for task_id in sets.pilot
    ]
