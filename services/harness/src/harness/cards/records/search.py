"""Turn record search reads: the newest reading per spec_id and the refusals and settled statuses it leaves in force."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any

from common.mcp.search_gap import Gap, gap_clause, part_gap

from harness.cards.records.text import SearchReading
from harness.pipeline.execution.classify import RECOVERABLE_SPEC_CODES
from harness.plan.state.plan_slots import RefusedSpec

# The reading statuses whose own spec_id a search settled on: a `definite`
# part, and a candidate or nearest series the orchestrator fetched (`chosen`).
SETTLED_STATUSES = frozenset({"definite", "chosen"})


def newest_per_spec_id(readings: Sequence[SearchReading]) -> list[SearchReading]:
    """`readings`, oldest first, with each spec_id held only by its last reading.

    A reading with no spec_id of its own (a `no_data` or `candidates` part)
    stays wherever it stands.
    """
    last = {reading.spec_id: index for index, reading in enumerate(readings) if reading.spec_id}
    return [
        reading
        for index, reading in enumerate(readings)
        if reading.spec_id is None or last[reading.spec_id] == index
    ]


def unmet(
    variable: str,
    *,
    status: object,
    reason: str | None,
    warnings: Collection[str | None],
    departures: Collection[str | None],
) -> str:
    """Why a search part for `variable` has no series, as a clause
    (`common.mcp.search_gap.gap_clause`), `warnings` and `departures` being the codes of
    each. A `year_unavailable` departure says the years asked are what a dataset with no
    data lacks."""
    gap = unmet_gap(status=status, reason=reason, warnings=warnings)
    years = " in the years asked" if gap is Gap.NO_DATA and "year_unavailable" in departures else ""
    return gap_clause(gap, variable) + years


def unmet_gap(*, status: object, reason: str | None, warnings: Collection[str | None]) -> Gap:
    """Why a search part has no series (`common.mcp.search_gap.part_gap`). An unsupported part
    with no reason has no supported dataset."""
    if reason is None and status == "unsupported":
        return Gap.NOT_SUPPORTED
    return part_gap(reason, warnings)


def refusals_in_force(
    refused: Iterable[RefusedSpec], settled: Iterable[tuple[str, datetime | None]]
) -> frozenset[str]:
    """Every refused spec_id the planner may not pin, given when Search settled on each spec_id.

    `settled` holds a spec_id Search settled on and when the search was made,
    `None` when no time is known (`settled_by_readings`,
    `harness.agents.planner.submit.chain.refused_in_force`). It is read only when a refusal
    could be lifted. A refusal whose code
    `harness.pipeline.execution.classify.RECOVERABLE_SPEC_CODES` names is lifted by a search
    settling on its spec_id made after it: Search answered the refreshed or
    re-registered definition. Any other refusal holds until the next first
    draft, as does one stored with no code or time.
    """
    refused = tuple(refused)
    recoverable = {
        spec.spec_id: spec.refused_at
        for spec in refused
        if spec.code in RECOVERABLE_SPEC_CODES and spec.refused_at is not None
    }
    if not recoverable:
        return frozenset(spec.spec_id for spec in refused)
    recovered = {
        spec_id
        for spec_id, at in settled
        if at is not None
        and (refused_at := recoverable.get(spec_id)) is not None
        and at > refused_at
    }
    return frozenset(spec.spec_id for spec in refused if spec.spec_id not in recovered)


def settled_by_readings(
    readings: Iterable[Mapping[str, Any] | SearchReading],
) -> Iterator[tuple[str, datetime | None]]:
    """Each spec_id a search reading settles on (`SETTLED_STATUSES`), with when it was observed.
    A reading already validated is read as it is."""
    for raw in readings:
        reading = raw if isinstance(raw, SearchReading) else SearchReading.model_validate(raw)
        if reading.spec_id is not None and reading.status in SETTLED_STATUSES:
            yield reading.spec_id, reading.observed_at
