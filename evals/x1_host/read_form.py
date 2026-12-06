"""Checks whether a `read(spec)` draft needs the search that made its reading or the
spec id alone suffices.

    uv run --package harness python evals/x1_host/read_form.py --out evals/x1_host/read_form.json

For every first-turn planner_entry task that ends in no refusal, the reference
payload is admitted over the task's recording and projected to the draft the
minimal planner would write for it (`planner.draft.project`). That draft is replayed
twice through the served planner's entry with a scripted model
(`evals/planner_entry/replay_drafts.py`): once over the readings the task's searches
stored, once with each reading's search-set fields cleared
(`x1host.read_form.spec_only`) and its measure named from its spec block, wherever
the entry reads them (`harness.reading_pins.HeldReadings.from_state`). The spec
blocks stay, since the prototype must rebuild those from the spec id.

Verdicts: `equal` when both replays stop alike and admit the same plan; `differs`,
with the plan fields that differ, when not; `no_spec_read` when the draft reads no
reading by its spec id; `inexpressible` when no draft states the payload. The
prototype offers `read(spec)` only when no task `differs`. Exits 0 then, else 1. No
model and no network.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "planner_entry"))
sys.path.insert(0, str(HERE))

import entry  # noqa: E402  # ty: ignore[import-not-found]  # on sys.path above
import replay_drafts  # noqa: E402  # ty: ignore[import-not-found]  # on sys.path above
import validate  # noqa: E402  # ty: ignore[import-not-found]  # on sys.path above
from harness.agents.planner.draft.model import InexpressibleError, Readings  # noqa: E402
from harness.agents.planner.draft.project import project  # noqa: E402
from harness.agents.planner.reads.reading_pins import HeldReadings  # noqa: E402
from harness.agents.planner.submit.chain import Proposal  # noqa: E402
from harness.graph.state import ORCHESTRATOR_SPECS_KEY  # noqa: E402
from harness.plan.model.plan import load_plan  # noqa: E402
from harness.turn_records import SearchReading  # noqa: E402
from x1host.read_form import SEARCH_FIELDS, spec_only  # noqa: E402

_FROM_STATE = HeldReadings.from_state.__func__


@contextlib.contextmanager
def cleared_readings() -> Generator[None]:
    """Inside the block, every reader of the entry's own readings gets them with
    their search-set fields cleared."""

    def from_state(cls: type[HeldReadings], state: Any) -> HeldReadings:
        held = _FROM_STATE(cls, state)
        blocks = state.get(ORCHESTRATOR_SPECS_KEY) or {}
        own = tuple(
            SearchReading.model_validate(
                spec_only(r.model_dump(mode="json", exclude_none=True), blocks)
            )
            for r in held.own
        )
        return HeldReadings(earlier=held.earlier, own=own, blocks=held.blocks)

    HeldReadings.from_state = classmethod(from_state)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        HeldReadings.from_state = classmethod(_FROM_STATE)


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """The paths at which `a` and `b` differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            d
            for key in sorted(set(a) | set(b))
            for d in differences(a.get(key), b.get(key), f"{path}.{key}")
        ]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in differences(x, y, f"{path}[{i}]")
        ]
    return [] if a == b else [f"{path}: {str(a)[:80]!r} | {str(b)[:80]!r}"]


async def _replay(task: Any, draft: dict[str, Any], recording: Any) -> tuple[list[Any], list[Any]]:
    plans: list[Any] = []

    async def translating(call: Any) -> dict[str, object]:
        plan = load_plan(call.state)
        plans.append(None if plan is None else plan.model_dump(mode="json"))
        return await replay_drafts.untranslated(call)

    record = {
        "task": task.id,
        "schema": entry.RECORD_SCHEMA,
        "arm": "baseline",
        "output": {"drafts": [draft]},
    }
    rows = await replay_drafts.replay_record(task, record, recording, translate=translating)
    return [list(row) for row in rows], plans


async def check(task: Any) -> dict[str, Any]:
    recording = entry.load_recording(task.recording_id)
    served = await validate.served_state(task, recording)
    try:
        projected = project(Proposal(**task.reference_payload), Readings.from_state(served.state))
    except InexpressibleError as error:
        return {"verdict": "inexpressible", "why": str(error)[:200]}
    draft = projected.model_dump(mode="json", exclude_none=True)
    if not any(step.get("spec") for step in draft.get("steps", [])):
        return {"verdict": "no_spec_read"}
    searched = await _replay(task, draft, recording)
    with cleared_readings():
        cleared = await _replay(task, draft, recording)
    if searched == cleared:
        return {"verdict": "equal"}
    return {
        "verdict": "differs",
        "searched": searched[0],
        "cleared": cleared[0],
        "fields": differences(searched[1], cleared[1])[:12],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated task ids")
    args = parser.parse_args(argv)
    entry.quiet_logs()
    tasks = [t for t in entry.load_tasks() if t.first_proposal_refusal is None]
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.id in wanted]
    results = {}
    for task in tasks:
        results[task.id] = asyncio.run(check(task))
        print(f"{results[task.id]['verdict']:<14} {task.id}")
    counts: dict[str, int] = {}
    for result in results.values():
        counts[result["verdict"]] = counts.get(result["verdict"], 0) + 1
    form = (
        "read(measure, who) alone" if counts.get("differs") else "read(spec) and read(measure, who)"
    )
    body = {
        "read_form": form,
        "counts": counts,
        "fields_cleared": sorted(SEARCH_FIELDS),
        "tasks": results,
    }
    args.out.write_text(json.dumps(body, indent=1) + "\n")
    print(f"{counts}: {form} -> {args.out}")
    return 1 if counts.get("differs") else 0


if __name__ == "__main__":
    sys.exit(main())
