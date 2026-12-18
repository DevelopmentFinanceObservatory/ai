"""The held-back and reported-share facts dfo-apis states on a read's coverage.

`HeldBack` is a run of years a read's source holds back unless the read opts in (a
source's partly reported years, or the projected years of an estimate). It sits in
`held_back` on Search's `resolved.coverage` and a get_data manifest's `coverage`; an
absent or empty list means nothing was held back. A read states every run its source
holds, whatever its window; `served` says whether it served the years or left them
out, and `reached_held_back` keeps the runs the window reaches.

Models drop unseen fields, and `valid_entries` drops an entry outside the contract
with a warning, keeping the rest.
"""

import logging
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

logger = logging.getLogger(__name__)


class ReportedShare(BaseModel):
    """What fraction (`share`) of year `against` a partial period holds,
    compared on one `value` or on the `series` count: 0 or more, and above 1
    when the partial period already exceeds `against`."""

    model_config = ConfigDict(extra="ignore")
    basis: Literal["value", "series"]
    share: float
    against: int


class HeldBack(BaseModel):
    """Years `start_year` to `end_year` of `kind` that a source (`source`, shown
    as `source_name`) marks or continues: served when the read's `include`
    opted into them (`served`), left out otherwise. `reported_share` is set on
    a partial run only."""

    model_config = ConfigDict(extra="ignore")
    kind: Literal["partial", "projected"]
    served: bool = False
    source: str
    source_name: str | None = None
    start_year: int
    end_year: int
    reported_share: ReportedShare | None = None


def valid_entries[M: BaseModel](
    model: type[M], entries: Iterable[object], *, field: str, label: str | None
) -> list[M]:
    """Each of `entries` that validates as `model`, in order. A failure is dropped with
    a warning naming `field` (the list) and `label` (the spec_id or provenance read)."""
    kept: list[M] = []
    for index, entry in enumerate(entries):
        try:
            kept.append(model.model_validate(entry))
        except ValidationError as exc:
            logger.warning(
                "dropped %s[%d] of %s: %s",
                field,
                index,
                label or "an unnamed read",
                exc.errors(include_url=False, include_input=False),
            )
    return kept


def held_back_of(coverage: Mapping[str, Any], *, label: str | None = None) -> tuple[HeldBack, ...]:
    """The held-back runs of a `coverage` block, served or not; empty when none."""
    entries = coverage.get("held_back")
    if not isinstance(entries, list):
        return ()
    return tuple(valid_entries(HeldBack, entries, field="held_back", label=label))


def held_back_runs_of(
    coverage: Mapping[str, Any], *, label: str | None = None
) -> tuple[HeldBack, ...]:
    """The runs of years a `/v2` `coverage` block states its sources hold back or served
    (`held_back_runs`), each a partly reported run where it says `partial` and a
    projected one otherwise; empty when it states none. A run that does not read as one
    is dropped with a warning naming `label`."""
    runs = coverage.get("held_back_runs")
    if not isinstance(runs, list):
        return ()
    return tuple(
        valid_entries(
            HeldBack,
            (
                {**run, "kind": "partial" if run.get("partial") else "projected"}
                for run in runs
                if isinstance(run, Mapping)
            ),
            field="held_back_runs",
            label=label,
        )
    )


def reaches_left_out(start_year: int, *, last_year: int | None) -> bool:
    """Whether a read whose years end in `last_year` reaches a left-out run starting in
    `start_year`: it ends at or after the year before. No last year reaches it."""
    return last_year is None or last_year >= start_year - 1


def reached_held_back(
    coverage: Mapping[str, Any], *, label: str | None = None
) -> tuple[HeldBack, ...]:
    """The runs of a `coverage` block its read's window reaches: every served run, and
    each left-out run where the window ends at or after the year before it starts
    (`reaches_left_out`). Runs the window never reaches are dropped."""
    window = coverage.get("window")
    end = window.get("end_year") if isinstance(window, Mapping) else None
    last_year = end if isinstance(end, int) else None
    return tuple(
        run
        for run in held_back_of(coverage, label=label)
        if run.served or reaches_left_out(run.start_year, last_year=last_year)
    )


def newest_complete_year(end_year: int, runs: Iterable[HeldBack]) -> int:
    """The last year at or before `end_year` that no left-out run holds: `end_year`
    unless a run covers it, else the year before that run, checked against the others."""
    left_out = [run for run in runs if not run.served]
    year = end_year
    while covering := next(
        (run for run in left_out if run.start_year <= year <= run.end_year), None
    ):
        year = covering.start_year - 1
    return year


def served_window(window: Mapping[str, Any], runs: Iterable[HeldBack]) -> Mapping[str, Any]:
    """`window` with its end moved to `newest_complete_year` over the left-out `runs`;
    unchanged without an end year or when every year falls in left-out runs."""
    end = window.get("end_year")
    if not isinstance(end, int):
        return window
    start = window.get("start_year")
    year = newest_complete_year(end, runs)
    if year == end or (isinstance(start, int) and year < start):
        return window
    return {**window, "end_year": year}
