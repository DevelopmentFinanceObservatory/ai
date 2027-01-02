"""How many latest years the results of a plan hold, as the plan states them.

A read of its latest years is a dataset requirement with a filter after it that keeps
them, each end counted from the newest year (`harness.agents.planner.draft.lower_ops.latest_years`).
A result over that filter holds the same years wherever each step between keeps them, so a
card on it draws that many (`harness.tools.charts`).
"""

from __future__ import annotations

from collections.abc import Mapping

from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    RankRequirement,
    inputs_of,
)
from harness.plan.terms.records import GroupBy, PeriodThreshold, RelativePeriod


def result_latest_years(plan: Plan, requirement_id: str) -> int | None:
    """How many latest years, counted from the newest, the rows of `requirement_id` hold a
    year each of; `None` where they hold other years, or one value over several."""
    return _held({r.id: r for r in plan.evidence_requirements}, requirement_id)


def fetched_latest_years(
    plan: Plan, *, spec_id: str, first_year: int, origins: Mapping[str, str]
) -> int | None:
    """How many latest years `plan` reads of the dataset `spec_id` where `first_year` is the
    first of them, so a fetch of it from that year on draws the plan's years; else `None`.
    `origins` maps a copy of a dataset over another window to the dataset it copies."""
    by_id = {r.id: r for r in plan.evidence_requirements}
    for requirement in by_id.values():
        if not isinstance(requirement, FilterRequirement):
            continue
        read, bounds = by_id.get(requirement.input_id), _year_bounds(requirement)
        if (count := _counted(bounds)) is None or not isinstance(read, DatasetRequirement):
            continue
        pin = read.source_spec_id
        if pin is not None and origins.get(pin, pin) == spec_id and bounds[0].year == first_year:
            return count
    return None


def _held(by_id: Mapping[str, EvidenceRequirement], requirement_id: str) -> int | None:
    requirement = by_id.get(requirement_id)
    if requirement is None or _one_value_over_years(requirement):
        return None
    if isinstance(requirement, FilterRequirement) and (bounds := _year_bounds(requirement)):
        return _counted(bounds)
    if isinstance(requirement, RankRequirement) and requirement.window_start is not None:
        window = requirement.rolling
        return None if window is None else _between(window.window_start, window.window_end)
    counts = {_held(by_id, read) for read in inputs_of(requirement)}
    return counts.pop() if len(counts) == 1 else None


def _one_value_over_years(requirement: EvidenceRequirement) -> bool:
    match requirement:
        case AggregateRequirement():
            return GroupBy.PERIOD not in requirement.group_by
        case RankRequirement():
            return not requirement.per_period
        case _:
            return isinstance(requirement, GrowthRequirement)


def _year_bounds(requirement: FilterRequirement) -> list[PeriodThreshold]:
    return [p for p in requirement.predicates if isinstance(p, PeriodThreshold)]


def _counted(bounds: list[PeriodThreshold]) -> int | None:
    """The years `bounds` keep where they are a first year counted from the newest and the
    newest itself, else `None`."""
    if [bound.op for bound in bounds] != ["gte", "lte"]:
        return None
    return _between(bounds[0].rolling, bounds[1].rolling)


def _between(first: RelativePeriod | None, newest: RelativePeriod | None) -> int | None:
    """The years from `first` to `newest`, where that is the newest year there is."""
    if first is None or newest is None or newest.offset != 0:
        return None
    return 1 - first.offset
