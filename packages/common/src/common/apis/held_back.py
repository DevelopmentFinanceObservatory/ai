"""The held-back and reported-share facts dfo-apis states on a read's coverage.

A read states every run its source has, whatever its window: `served` says whether it served the
years, and `within_read` keeps the runs the read's years reach. An entry outside the contract is
dropped with a warning, and the rest are kept.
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
    """`field` and `label` name the list and the read in the warning."""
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
    """Served or not."""
    entries = coverage.get("held_back")
    if not isinstance(entries, list):
        return ()
    return tuple(valid_entries(HeldBack, entries, field="held_back", label=label))


def held_back_runs_of(
    coverage: Mapping[str, Any], *, label: str | None = None
) -> tuple[HeldBack, ...]:
    """A run is partly reported where it says `partial`, and projected otherwise. One that does not
    read as a run is dropped with a warning.
    """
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
    """It ends at or after the year before `start_year`. No last year reaches it."""
    return last_year is None or last_year >= start_year - 1


def read_end(run: HeldBack, *, last_year: int | None) -> HeldBack:
    """Cuts a served run's last year to `last_year`."""
    if not run.served or last_year is None or not run.start_year <= last_year < run.end_year:
        return run
    return run.model_copy(update={"end_year": last_year})


def within_read(runs: Iterable[HeldBack], *, last_year: int | None) -> tuple[HeldBack, ...]:
    """Every served run, to its `read_end`, and each left-out run it `reaches_left_out`."""
    return tuple(
        read_end(run, last_year=last_year)
        for run in runs
        if run.served or reaches_left_out(run.start_year, last_year=last_year)
    )
