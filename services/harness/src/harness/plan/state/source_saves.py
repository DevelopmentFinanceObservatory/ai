from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.plan.state.plan_slots import (
    FOUND_SOURCES_SLOT,
    PIN_SOURCES_SLOT,
    aligned_pins,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import (
    FOUND_BY_BLOCK_KEY,
    READ_ROWS_BLOCK_KEY,
    SHOWING_KEYS,
    save_found_sources,
)


def save_read_sources(state: SessionState, blocks: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold `blocks`, by spec_id, the blocks a scope read or the price gate answered
    with no words of its own, beside the found sources' blocks already held
    (`save_found_sources`).

    Each block carries the rows (`_bound_refs`) of the block on record it was read
    from. Rows no discovery search recorded are marked (`READ_ROWS_BLOCK_KEY`):
    those of a block the planner was shown, a compile or this turn's search, and
    any other than those of the unmarked found block held for the spec_id. A block
    that carries the marker keeps it. A block holding the rows of a found block a
    search stamped (`FOUND_BY_BLOCK_KEY`), or of one stored before blocks were
    marked, holds a search's rows and is written unmarked, so a later search
    replaces them (`save_searched_sources`).
    """
    found = FOUND_SOURCES_SLOT.read(state)
    shown = PIN_SOURCES_SLOT.read(state)
    compiled = {pin.spec_id for pin in aligned_pins(state) if pin.block is not None}
    written: dict[str, Mapping[str, Any]] = {}
    for spec_id, block in blocks.items():
        prior = found.get(spec_id)
        searched = (
            spec_id not in shown
            and spec_id not in compiled
            and prior is not None
            and not prior.get(READ_ROWS_BLOCK_KEY)
            and block.get("_bound_refs") == prior.get("_bound_refs")
        )
        written[spec_id] = (
            block
            if not block.get("_bound_refs") or FOUND_BY_BLOCK_KEY in block or searched
            else {**block, READ_ROWS_BLOCK_KEY: True}
        )
    save_found_sources(state, written)


def save_searched_sources(
    state: SessionState, blocks: Mapping[str, Mapping[str, Any]], *, revision: str
) -> None:
    """Hold `blocks`, by spec_id, the blocks a discovery search for the draft
    `revision` found, beside the found sources' blocks already held (`with_blocks`).

    Each is stamped with `revision` (`FOUND_BY_BLOCK_KEY`). A held block whose
    rows no discovery search recorded (`READ_ROWS_BLOCK_KEY`) keeps them, its
    source mentions and its marker: no record holds them, and whether a sibling
    search for the draft is on record yet would otherwise decide which rows it
    holds. Every other held block is replaced, a search's or one stored before
    blocks were marked: its rows are a search's, which the discovery log holds
    (`harness.pipeline.translation.discovery.log.DiscoveryLog`), and admission reads the block's
    rows for the words the user last used.
    """
    held = FOUND_SOURCES_SLOT.read(state)
    written: dict[str, Mapping[str, Any]] = {}
    for spec_id, block in blocks.items():
        prior = held.get(spec_id)
        if prior is not None and prior.get("_bound_refs") and prior.get(READ_ROWS_BLOCK_KEY):
            written[spec_id] = {
                **{key: value for key, value in block.items() if key not in SHOWING_KEYS},
                **{key: prior[key] for key in SHOWING_KEYS if key in prior},
            }
        else:
            written[spec_id] = {**block, FOUND_BY_BLOCK_KEY: revision}
    save_found_sources(state, written)
