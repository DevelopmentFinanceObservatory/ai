"""The arms a run can set against the baseline.

An arm runs a planner entry (`entry`, an `entry.Entry`) and may change what that
planner is shown: each of its `edits` rewrites each request the planner's google-genai
client is sent (`entry.RequestEdit`). Every arm runs the served planner's entry
(`minimal_entry.minimal_entry`) unless it names another, so an arm with only edits
tries a declaration or instruction change before it is written into the planner. A
planner that writes another output shape plugs in as an arm with an entry of its own,
which returns an `entry.EntryRun`. `run.py ARM` runs the arm, `BASELINE` and `REPLICA`
together, interleaved, into one run directory, the only input `decide.py` reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from evals.planner_entry.entry import eval_module
from evals.planner_entry.recordings import Task
from evals.planner_entry.request_edits import RequestEdit
from evals.planner_entry.run_types import Entry, EntryRun, EntrySettings, EntrySurface


async def served(
    task: Task,
    recording: Mapping[str, Any],
    surface: EntrySurface,
    *,
    settings: EntrySettings,
) -> EntryRun:
    """The served planner's entry (`minimal_entry.minimal_entry`), read when a run of
    it starts (`entry.eval_module`)."""
    entry = eval_module("minimal_entry").minimal_entry
    return await entry(task, recording, surface, settings=settings)


@dataclass(frozen=True)
class Arm:
    name: str
    description: str
    edits: tuple[RequestEdit, ...] = ()
    entry: Entry = served


BASELINE = "baseline"
REPLICA = "baseline-replica"
BASELINE_AA = "baseline-aa"

ARMS: dict[str, Arm] = {
    arm.name: arm
    for arm in (
        Arm(BASELINE, "The planner as the harness serves it."),
        Arm(
            REPLICA,
            "The baseline under a second name, for the A/A run that shows the noise floor.",
        ),
        Arm(
            BASELINE_AA,
            "The baseline under a third name, a candidate that is the baseline, which "
            "`decide.py` must adopt: the check that the instrument finds no difference "
            "where there is none.",
        ),
    )
}
