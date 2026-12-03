"""The cells of a run that count: one record per (arm, task, repetition).

`decide.py` and `summarise.py` both read a run through `scored_cells`, so the two
agree on which cells they score. A cell counts when its last record that did not
end in an error ran to a result the arm owns. A cell that has only error records
(`ERRORED`), missed its recording (`MISSED`), or is `UNSCORED` (a stage saw dev fail
on each of its attempts and reached no verdict) says nothing of the arm and counts
for neither; `decide.py` refuses a run holding any it was not told to leave out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ERRORED = "errored"
MISSED = "missed the recording"
UNSCORED = "unscored"

type Cell = tuple[str, str, int]


def latest(records: Iterable[Mapping[str, Any]]) -> dict[Cell, Mapping[str, Any]]:
    """One record per (arm, task, rep): the last that is not an error, else the last."""
    chosen: dict[Cell, Mapping[str, Any]] = {}
    for record in records:
        key = (record["arm"], record["task"], record["rep"])
        held = chosen.get(key)
        if held is None or held["status"] == "error" or record["status"] != "error":
            chosen[key] = record
    return chosen


def unscored_record(record: Mapping[str, Any]) -> bool:
    """Whether `record` ended with no verdict on account of dev (`Verdict.UNSCORED`)."""
    match = record.get("result_match")
    return isinstance(match, Mapping) and match.get("verdict") == "unscored"


def left_out_reason(record: Mapping[str, Any]) -> str | None:
    """Why a cell whose latest record is `record` counts for nothing, or `None`."""
    if record["status"] == "error":
        return ERRORED
    if record["surface_misses"]:
        return MISSED
    if unscored_record(record):
        return UNSCORED
    return None


@dataclass(frozen=True)
class Cells:
    """The latest record of each cell of `arms`, and why each that does not count
    does not."""

    chosen: Mapping[Cell, Mapping[str, Any]]
    left_out: Mapping[Cell, str]

    def scored(self, arm: str) -> list[Mapping[str, Any]]:
        """The records of `arm` that count, in task and repetition order."""
        return [
            record
            for key, record in sorted(self.chosen.items())
            if key[0] == arm and key not in self.left_out
        ]

    def with_reason(self, reason: str) -> list[Cell]:
        """The cells left out for `reason`."""
        return sorted(key for key, why in self.left_out.items() if why == reason)


def scored_cells(
    records: Iterable[Mapping[str, Any]], arms: Sequence[str], *, reps: int | None = None
) -> Cells:
    """The cells of `arms` in `records`, over repetitions 1 to `reps` when given: each
    one's latest record, and the reason each that does not count is left out."""
    chosen = {
        key: record
        for key, record in latest(r for r in records if r["arm"] in arms).items()
        if reps is None or key[2] <= reps
    }
    left_out = {
        key: reason for key, record in chosen.items() if (reason := left_out_reason(record))
    }
    return Cells(chosen, left_out)
