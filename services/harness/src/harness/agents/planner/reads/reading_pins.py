"""The pins a planner entry admits, read off the conversation's search readings. Admission's pin
sources and the draft's readings both read pins here, so a pin admits as lowering read it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from common.apis.identity_view import is_version_2

from harness.cards.records.chips import named_spec_ids
from harness.cards.records.search import SETTLED_STATUSES
from harness.cards.records.text import SearchReading
from harness.plan.search.answer import ANSWER_ENTRY_KEY
from harness.plan.state.plan_slots import (
    EarlierBlocks,
    PinSource,
    current_earlier_blocks,
    earlier_blocks,
    recorded_identity,
    warning_codes,
)
from harness.plan.state.slot import SessionState
from harness.turn.slots.keys import (
    ORCHESTRATOR_DEFINITIONS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPEC_WARNINGS_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)


@dataclass(frozen=True)
class HeldReadings:
    """The conversation's search readings, oldest first, with one lookup of the blocks earlier turns
    stored.
    """

    earlier: tuple[SearchReading, ...]
    own: tuple[SearchReading, ...]
    blocks: EarlierBlocks

    @classmethod
    def from_state(cls, state: SessionState) -> HeldReadings:
        return cls(
            earlier=tuple(
                SearchReading.model_validate(raw)
                for raw in ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("readings", ())
            ),
            own=tuple(
                SearchReading.model_validate(raw) for raw in ORCHESTRATOR_SEARCHES_SLOT.read(state)
            ),
            blocks=earlier_blocks(),
        )

    @contextlib.contextmanager
    def current(self) -> Generator[None]:
        """Make `blocks` the current conversation's lookup, so every read uses the same index."""
        token = current_earlier_blocks.set(lambda: self.blocks)
        try:
            yield
        finally:
            current_earlier_blocks.reset(token)

    @property
    def readings(self) -> tuple[SearchReading, ...]:
        return (*self.earlier, *self.own)


def pin_sources(
    state: SessionState,
    held: HeldReadings,
    shown: Sequence[str],
    *,
    excluded: Collection[str] = (),
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown` less `excluded`. An earlier turn's spec_id needs the
    definition the conversation recorded for its dataset: without one, the evidence check refuses
    the source as unverified.
    """
    prior = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state)
    blocks = ORCHESTRATOR_SPECS_SLOT.read(state)
    searched = {*_named(held.own), *blocks}
    earlier = _named(held.earlier) - searched
    recorded = {
        spec_id: found.identity
        for spec_id in shown
        if spec_id in earlier
        and (found := recorded_identity(spec_id)) is not None
        and is_version_2(found.identity)
    }
    sources = _pin_sources(
        held.readings,
        shown,
        blocks=blocks,
        earlier=earlier,
        warnings={
            **prior.get("warnings", {}),
            **ORCHESTRATOR_SPEC_WARNINGS_SLOT.read(state),
        },
        definitions={**recorded, **ORCHESTRATOR_DEFINITIONS_SLOT.read(state)},
    )
    return {spec_id: source for spec_id, source in sources.items() if spec_id not in excluded}


def _named(readings: Iterable[SearchReading]) -> set[str]:
    return {spec_id for reading in readings for spec_id in named_spec_ids(reading)}


def _pin_sources(
    readings: Sequence[SearchReading],
    shown: Sequence[str],
    *,
    blocks: Mapping[str, Any],
    earlier: Collection[str],
    warnings: Mapping[str, Any],
    definitions: Mapping[str, Any] | None = None,
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown`, from the block and warnings `search` stored for it.

    A spec_id in `earlier` has no block here, since a pin of it reads the one that turn stored and
    this session must not store it again. A pin is settled when a reading with a settled status
    names it as its spec_id, not when it was only offered as a candidate. A fetched price sibling
    settles as a separate source, since its block elects the count search elected for the source
    that offered it.
    """
    definitions = definitions or {}
    settled = [reading for reading in readings if reading.status in SETTLED_STATUSES]
    elected = {reading.spec_id for reading in settled if reading.other_count_of is None}
    counts_of = {
        reading.spec_id: reading.other_count_of
        for reading in settled
        if reading.other_count_of is not None
    }
    newest = {reading.spec_id: reading for reading in settled}
    sources: dict[str, PinSource] = {}
    for spec_id in shown:
        from_earlier = spec_id in earlier
        reading = newest.get(spec_id)
        block = None if from_earlier else blocks.get(spec_id)
        part = (block or {}).get(ANSWER_ENTRY_KEY)
        sources[spec_id] = PinSource(
            provenance_ref=reading.provenance_ref if reading else None,
            provenance_account=reading.provenance_account if reading else None,
            block=block,
            answer=dict(part) if isinstance(part, Mapping) else None,
            definition=dict(definitions[spec_id]) if spec_id in definitions else None,
            warnings=warning_codes(warnings.get(spec_id)),
            settled=spec_id in elected or spec_id in counts_of,
            earlier_turn=from_earlier,
            other_count_of=None if spec_id in elected else counts_of.get(spec_id),
            asked_roles=tuple(reading.asked_roles) if reading else (),
        )
    return sources


__all__ = ["HeldReadings", "pin_sources"]
