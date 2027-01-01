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
    """Save the blocks a scope read or the price gate answered with no words of its own.

    Each has the rows (`_bound_refs`) of the block it was read from. Rows no discovery search
    recorded are marked `READ_ROWS_BLOCK_KEY`, so a later search keeps them. A search's rows are
    saved unmarked, so a later search replaces them.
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
    """Save the blocks a discovery search for the draft `revision` found, stamped with it.

    A saved block marked `READ_ROWS_BLOCK_KEY` keeps its rows, source mentions and marker, since no
    other record has them, and the result would otherwise depend on whether a sibling search is on
    record yet. Every other is replaced: the discovery log has a search's rows.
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
