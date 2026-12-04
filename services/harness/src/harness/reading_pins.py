"""The pins a planner entry admits, read off the conversation's search readings.

`pin_sources` gives each spec_id a reading in the conversation names a
`planner.plan.PinSource`: the block and warnings Search stored for it this turn, or
the block an earlier turn stored, and whether a reading settled on it. The served
planner's pin sources (`planner.minimal.agent`) and the draft vocabulary's readings
(`planner.draft`) read pins this way, so a pin admits as lowering read it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from planner.plan import PinSource, SessionState, warning_codes

from harness.graph.state import (
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    stored_mapping,
    stored_sequence,
)
from harness.turn_records import SETTLED_STATUSES, SearchReading, named_spec_ids


def pin_sources(
    state: SessionState,
    readings: Sequence[Mapping[str, Any]],
    shown: Sequence[str],
    *,
    excluded: Collection[str] = (),
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown` less `excluded`, the pins a planner
    entry over `state` admits (`_reading_pin_sources`). An earlier turn's
    spec_id pins from the block its own turn stored; this turn's search of
    one replaces it."""
    prior = stored_mapping(state, ORCHESTRATOR_PRIOR_LEDGER_KEY)
    blocks = stored_mapping(state, ORCHESTRATOR_SPECS_KEY)
    searched = {*_named(stored_sequence(state, ORCHESTRATOR_SEARCHES_KEY)), *blocks}
    sources = _reading_pin_sources(
        readings,
        shown,
        blocks=blocks,
        earlier=_named(prior.get("readings", ())) - searched,
        warnings={
            **prior.get("warnings", {}),
            **(state.get(ORCHESTRATOR_SPEC_WARNINGS_KEY) or {}),
        },
    )
    return {spec_id: source for spec_id, source in sources.items() if spec_id not in excluded}


def _named(readings: Iterable[Mapping[str, Any]]) -> set[str]:
    """Every spec_id `readings` name, as their own or as a candidate."""
    return {
        spec_id
        for reading in readings
        for spec_id in named_spec_ids(SearchReading.model_validate(reading))
    }


def _reading_pin_sources(
    readings: Sequence[Mapping[str, Any]],
    shown: Sequence[str],
    *,
    blocks: Mapping[str, Any],
    earlier: Collection[str],
    warnings: Mapping[str, Any],
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown`, from the block and warnings `search` stored for it.

    A spec_id in `earlier`, which an earlier turn's reading names and no
    search this turn returned, is marked `earlier_turn` and holds no block:
    a pin of it reads the one that turn stored (`PinSource.spec_block`), so
    the turn's session never re-stores it. Any other takes this turn's block
    (`blocks`). Settled when a reading with a `SETTLED_STATUSES` status
    holds it as its own spec_id; a spec_id only ever offered as a candidate
    is not. A spec_id that only readings of another count settle
    (`SearchReading.other_count_of`) names the source that offered it. Each
    keeps the parties its settling reading asked for. A fetched price sibling
    (`SearchReading.sibling_of` on axis `unit`) settles as its own source,
    since its block elects the count search elected for the source that
    offered it.
    """
    settled = [
        parsed
        for parsed in (SearchReading.model_validate(reading) for reading in readings)
        if parsed.status in SETTLED_STATUSES
    ]
    elected = {reading.spec_id for reading in settled if reading.other_count_of is None}
    counts_of = {
        reading.spec_id: reading.other_count_of
        for reading in settled
        if reading.other_count_of is not None
    }
    sources: dict[str, PinSource] = {}
    for spec_id in shown:
        from_earlier = spec_id in earlier
        reading = next((r for r in reversed(settled) if r.spec_id == spec_id), None)
        sources[spec_id] = PinSource(
            provenance_ref=reading.provenance_ref if reading else None,
            provenance_account=reading.provenance_account if reading else None,
            block=None if from_earlier else blocks.get(spec_id),
            warnings=warning_codes(warnings.get(spec_id)),
            settled=spec_id in elected or spec_id in counts_of,
            earlier_turn=from_earlier,
            other_count_of=None if spec_id in elected else counts_of.get(spec_id),
            asked_roles=tuple(reading.asked_roles) if reading else (),
        )
    return sources


__all__ = ["pin_sources"]
