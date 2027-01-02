"""The pins a planner entry admits, read off the conversation's search readings.

`pin_sources` gives each spec_id a reading in the conversation names a
`harness.plan.state.plan_slots.PinSource`: the block and warnings Search stored for
it this turn, or the block an earlier turn stored, and whether a reading settled on
it. The served planner's pin sources (`harness.agents.planner.run`) and the draft
vocabulary's readings (`harness.agents.planner.draft`) read pins this way, so a pin
admits as lowering read it.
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
    """The conversation's search readings as a planner entry reads them, each
    validated once: the earlier turns' (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and this
    turn's (`ORCHESTRATOR_SEARCHES_KEY`), oldest first, with one lookup of the
    blocks earlier turns stored (`plan_slots.earlier_blocks`), which indexes
    them at its first use. The entry's preparation takes them once and hands
    them to each reader: the pin sources (`pin_sources`), the brief's list
    (`harness.agents.planner.prompt.brief.listed_readings`) and lowering's readings
    (`harness.agents.planner.draft.model.Readings.from_state`)."""

    earlier: tuple[SearchReading, ...]
    own: tuple[SearchReading, ...]
    blocks: EarlierBlocks

    @classmethod
    def from_state(cls, state: SessionState) -> HeldReadings:
        """The readings `state` holds, and the current conversation's lookup."""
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
        """Make `blocks` the current conversation's lookup
        (`plan_slots.current_earlier_blocks`) inside the block, so a read of an
        earlier turn's block that the readers given these readings make through
        `plan_slots.earlier_blocks`, such as admission's prices, uses the same
        index."""
        token = current_earlier_blocks.set(lambda: self.blocks)
        try:
            yield
        finally:
            current_earlier_blocks.reset(token)

    @property
    def readings(self) -> tuple[SearchReading, ...]:
        """Every reading, the earlier turns' first
        (`harness.turn.slots.searches.conversation_readings`)."""
        return (*self.earlier, *self.own)


def pin_sources(
    state: SessionState,
    held: HeldReadings,
    shown: Sequence[str],
    *,
    excluded: Collection[str] = (),
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown` less `excluded`, the pins a planner
    entry over `state`, whose readings `held` holds, admits
    (`_pin_sources`). An earlier turn's spec_id pins from the block its
    own turn stored, with the version 2 definition the conversation recorded for its
    dataset (`plan_slots.recorded_identity`): without one, the evidence check refuses
    the source as unverified. This turn's search of one replaces it."""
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
    """Every spec_id `readings` name, as their own or as a candidate."""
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

    A spec_id in `earlier`, which an earlier turn's reading names and no
    search this turn returned, is marked `earlier_turn` and holds no block:
    a pin of it reads the one that turn stored (`PinSource.spec_block`), so
    the turn's session never re-stores it. Any other takes this turn's block
    (`blocks`). Settled when a reading with a `SETTLED_STATUSES` status
    holds it as its own spec_id; a spec_id only ever offered as a candidate
    is not. A spec_id that only readings of another count settle
    (`SearchReading.other_count_of`) names the source that offered it. Each
    keeps the parties its settling reading asked for, the newest settling
    reading's. A fetched price sibling (`SearchReading.sibling_of` on axis
    `unit`) settles as its own source, since its block elects the count
    search elected for the source that offered it. A block keeping a `/v2` part
    (`ANSWER_ENTRY_KEY`), as a dataset described on route 4 is held, holds it as
    the source's `answer`, with the definition on record for its
    dataset (`definitions`, by dataset id).
    """
    definitions = definitions or {}
    settled = [reading for reading in readings if reading.status in SETTLED_STATUSES]
    elected = {reading.spec_id for reading in settled if reading.other_count_of is None}
    counts_of = {
        reading.spec_id: reading.other_count_of
        for reading in settled
        if reading.other_count_of is not None
    }
    # The newest settling reading of each spec_id, a later one replacing an earlier.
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
