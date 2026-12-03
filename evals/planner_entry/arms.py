"""The arms a run can set against the baseline.

An arm runs a planner entry (`entry`, an `entry.Entry`) and may change what that
planner is shown: each of its `edits` rewrites each request the planner's google-genai
client is sent (`entry.RequestEdit`). The baseline's entry is the served planner's
(`entry.baseline_entry`); an arm with only edits runs that same entry, so add one here
to try a declaration or instruction change before writing it into the planner. A
planner that writes another output shape plugs in as an arm with an entry of its own,
which returns an `entry.EntryRun`. `run.py ARM` runs the arm, `BASELINE` and `REPLICA`
together, interleaved, into one run directory, the only input `decide.py` reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from entry import Entry, EntryRun, EntrySettings, EntrySurface, RequestEdit, Task, baseline_entry


@dataclass(frozen=True)
class Arm:
    name: str
    description: str
    edits: tuple[RequestEdit, ...] = ()
    entry: Entry = baseline_entry


async def minimal(
    task: Task,
    recording: Mapping[str, Any],
    surface: EntrySurface,
    *,
    settings: EntrySettings,
) -> EntryRun:
    """The minimal planner's entry (`minimal_entry.minimal_entry`), imported when a run
    of it starts, since a loader of this module that registers each eval module by
    name has not registered `minimal_entry`."""
    from minimal_entry import minimal_entry  # noqa: PLC0415

    return await minimal_entry(task, recording, surface, settings=settings)


BASELINE = "baseline"
REPLICA = "baseline-replica"
BASELINE_AA = "baseline-aa"
MINIMAL = "minimal"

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
        Arm(
            MINIMAL,
            "The minimal planner: a draft program through one plan tool, lowered, "
            "admitted, translated and compiled by the server (`planner.minimal`).",
            entry=minimal,
        ),
    )
}
