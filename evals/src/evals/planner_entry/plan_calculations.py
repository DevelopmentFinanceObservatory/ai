"""Write each reference plan's calculations, as the harness compiles the plan today.

`services/data-mcp/tests/get_data/test_reference_plans.py` compiles the verbs of
`services/analysis-mcp/tests/fixtures/reference_plan_calculations.json` over the datasets
they read. Neither service imports the harness, so this script writes the file from the
cases' recordings, with no model call and no network, and
`evals/tests/planner_entry/test_planner_entry_eval.py` compares each plan with it. A plan
that calculates nothing has no entry. When a plan does not compile, as with a setting the
services need unset, the script names the plan and the reason, exits 1 and leaves the file
as it was.

    just eval-planner-entry-calculations
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from harness.pipeline.early_mint import GET_DATA
from harness.plan.model.plan import Plan
from harness.plan.state.held_plan import load_plan

from evals.planner_entry.entry import TranslationCalls, quiet_logs
from evals.planner_entry.recordings import Task, load_recording, load_tasks
from evals.planner_entry.validate import (
    accepted_run,
    task_payloads,
    tool_schemas,
    translation_faults,
)

CALCULATIONS = (
    Path(__file__).resolve().parents[4]
    / "services/analysis-mcp/tests/fixtures/reference_plan_calculations.json"
)


def calculations(name: str, plan: Plan) -> dict[str, Any] | None:
    """The calculations of the compiled `plan`, or `None` where it has none: the datasets it
    reads with their definitions and units, the reading of each, the verbs over them, and
    those that answer an ask. A frame's columns are its key columns and each side its
    dataset leaves open."""
    workflow = plan.workflow
    assert workflow is not None
    datasets: dict[str, Any] = {}
    frames: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    for step in workflow.steps:
        if step.tool != GET_DATA:
            reads = {slot: binding.from_step for slot, binding in step.bindings.items()}
            verb = {"id": step.id, "verb": step.tool.name, "arguments": step.args, "reads": reads}
            steps.append(verb)
            continue
        source = workflow.source_of(step.id)
        assert source is not None
        datasets[source.spec_id] = {"definition": source.identity, "unit": source.unit_ref}
        left_open = {axis.column for axis in source.open_entity_axes or ()}
        frames[step.id] = {
            "dataset": source.spec_id,
            "columns": sorted({*step.expected_role_keys, *left_open}),
            "stat_vars": step.args.get("stat_vars"),
            "breakdown": step.args.get("breakdown"),
        }
    if not steps:
        return None
    answers = {output for answered in plan.answered for output in answered.outputs}
    return {
        "plan": name,
        "datasets": datasets,
        "frames": frames,
        "steps": steps,
        "results": sorted(answers & {step["id"] for step in steps}),
    }


class NotCompiled(Exception):  # noqa: N818 -- the state of one plan, not a fault of the script
    """A task's reference plan that did not compile, with the reason."""


async def reference_calculations(task: Task) -> dict[str, Any] | None:
    """The `calculations` of `task`'s reference plan, compiled over its recording.

    Raises:
        NotCompiled: The plan did not compile.
    """
    recording = load_recording(task.id)
    calls = TranslationCalls(recording.get("translation") or {}, schemas=await tool_schemas())
    run = await accepted_run(task, recording, task_payloads(task)[0], calls)
    plan = load_plan(run.state)
    if plan is None or plan.workflow is None:
        raise NotCompiled(_reason(run.error) or translation_faults(run, calls)[0])
    return calculations(task.id, plan)


def _reason(error: str | None) -> str | None:
    """What `error` (`Admitted.error`) says before its traceback."""
    if error is None:
        return None
    return error.partition("\nTraceback ")[0].strip()


async def main() -> None:
    quiet_logs()
    made: list[dict[str, Any] | None] = []
    failed: dict[str, list[str]] = {}
    for task in load_tasks():
        try:
            made.append(await reference_calculations(task))
        except NotCompiled as exc:
            failed.setdefault(str(exc), []).append(task.id)
    if failed:
        told = "\n".join(f"{', '.join(tasks)}: {reason}" for reason, tasks in failed.items())
        raise SystemExit(f"{told}\nThese plans did not compile, so {CALCULATIONS} is unchanged.")
    kept = [plan for plan in made if plan is not None]
    CALCULATIONS.write_text(json.dumps(kept, indent=1, sort_keys=True) + "\n")
    print(f"{len(kept)} plans written to {CALCULATIONS}")


if __name__ == "__main__":
    asyncio.run(main())
