"""The standing search blocks a plan holds, and the found and read sources saved for them."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any, overload

from harness.plan.search.answer import ANSWER_ENTRY_KEY
from harness.plan.search.envelope import NAMED_SETS_BLOCK_KEY
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY
from harness.plan.state.plan_slots import (
    ALIGNED_PIN_WARNINGS_SLOT,
    ALIGNED_PIN_WARNINGS_STATE_KEY,
    FOUND_SOURCES_SLOT,
    PIN_SOURCES_SLOT,
    SCOPE_UNREAD_BLOCK_KEY,
    AlignedPin,
    CompileKey,
    CompileWarnings,
    PinSource,
    WindowedPin,
    aligned_pins,
    earlier_blocks,
    states_scope_choices,
)
from harness.plan.state.slot import SessionState, valid_entries

logger = logging.getLogger(__name__)


def include_block(
    spec_id: str,
    *,
    blocks: Mapping[str, PinSource],
    copies: Mapping[str, WindowedPin],
) -> Mapping[str, Any] | None:
    """The spec block a retrieval of the pin `spec_id` reads its `include` against.

    For a windowed copy it is the block of the pin it was copied from. Admission and discovery both
    resolve it here.
    """
    copy = copies.get(spec_id)
    origin = copy.windowed_from if copy is not None else spec_id
    source = blocks.get(origin)
    return source.spec_block(origin) if source is not None else None


def save_found_sources(state: SessionState, blocks: Mapping[str, Mapping[str, Any]]) -> None:
    FOUND_SOURCES_SLOT.write(state, with_blocks(FOUND_SOURCES_SLOT.read(state), blocks))


# The `plan_revision` of the discovery search that wrote a found block's rows.
FOUND_BY_BLOCK_KEY = "_found_by"

# `True` when no discovery search recorded a found block's rows, so a later search leaves them.
READ_ROWS_BLOCK_KEY = "_rows_read"

# The definition dfo-apis stores for a found block's dataset, so its prices and measure read as a
# shown part's do.
DEFINITION_BLOCK_KEY = "_definition"

# What a block records of the search answer that served it, rather than of the series its spec_id
# names.
SHOWING_KEYS = (
    "_resolved_sources",
    "_bound_refs",
    NAMED_SETS_BLOCK_KEY,
    FOUND_BY_BLOCK_KEY,
    READ_ROWS_BLOCK_KEY,
)


@overload
def standing_block(
    holder: Mapping[str, Any],
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]: ...


@overload
def standing_block(
    holder: Mapping[str, Any] | None,
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None: ...


def standing_block(
    holder: Mapping[str, Any] | None,
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """The block read for one spec_id, `holder` itself when it stands.

    The block saying most about its scope choices (`_scope_rank`) stands: `holder`'s on a tie, then
    `compiled`'s, then each of `rivals`. Only the scope content moves, and `holder` keeps its
    `SHOWING_KEYS`.

    The planner's axes say who settled the choices, so they move with a rival's. A compile's name
    the axes alignment moved for another pin, so a compile standing for `holder` keeps `holder`'s.
    The user's choices are then not read as the planner's.
    """
    best, marks = holder, holder
    for rival, moves_marks in ((compiled, False), *((rival, True) for rival in rivals)):
        if rival is not None and _scope_rank(rival) > _scope_rank(best):
            best, marks = rival, rival if moves_marks else holder
    if best is holder or best is None:
        return best
    record = {key: holder[key] for key in SHOWING_KEYS if holder is not None and key in holder}
    axes = (marks or {}).get(PLANNER_AXES_BLOCK_KEY)
    return {
        **{
            key: value
            for key, value in best.items()
            if key not in SHOWING_KEYS and key != PLANNER_AXES_BLOCK_KEY
        },
        **record,
        **({PLANNER_AXES_BLOCK_KEY: axes} if axes else {}),
    }


def _scope_rank(block: Mapping[str, Any] | None) -> int:
    """How much `block` says about its scope choices.

    2 where it states them, 1 where Search counts it no other way, 0 where unread, -1 where absent.
    """
    if block is None:
        return -1
    if block.get(SCOPE_UNREAD_BLOCK_KEY):
        return 0
    return 2 if states_scope_choices(block) else 1


def with_blocks(
    held: Mapping[str, Mapping[str, Any]], blocks: Mapping[str, Mapping[str, Any]]
) -> dict[str, Mapping[str, Any]]:
    """`held` with each of `blocks`, a newer answer, whose scope content gives way where `held`'s
    says more.
    """
    return {
        **held,
        **{
            spec_id: dict(standing_block(block, held.get(spec_id)))
            for spec_id, block in blocks.items()
        },
    }


def _found_source(block: Mapping[str, Any]) -> PinSource:
    part = block.get(ANSWER_ENTRY_KEY)
    definition = block.get(DEFINITION_BLOCK_KEY)
    return PinSource(
        block=dict(block),
        answer=dict(part) if isinstance(part, Mapping) and part.get("status") else None,
        definition=dict(definition) if isinstance(definition, Mapping) else None,
    )


def compile_warnings(state: SessionState) -> dict[CompileKey, tuple[str, ...]]:
    """The warning codes of each compile's origin.

    An entry `CompileWarnings` rejects is left out with a log line, and its compile reads as older
    than the slot.
    """
    entries = valid_entries(
        ALIGNED_PIN_WARNINGS_SLOT.read(state),
        CompileWarnings,
        logger=logger,
        state_key=ALIGNED_PIN_WARNINGS_STATE_KEY,
    )
    return {entry.key: entry.warnings for entry in entries}


def held_sources(state: SessionState) -> dict[str, PinSource]:
    """The spec block on record for each spec_id: the shown datasets, then compiled pins, then found
    ones.

    Read it for what a spec_id is, not for how a pin was chosen: a compiled or found entry states
    its block alone. With several blocks for one spec_id, the first entry stays and `standing_block`
    decides its block.
    """
    return held_blocks(
        PIN_SOURCES_SLOT.read(state), aligned_pins(state), FOUND_SOURCES_SLOT.read(state)
    )


def held_blocks(
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    found: Mapping[str, Mapping[str, Any]],
) -> dict[str, PinSource]:
    compiled = tuple(compiled)
    compiled_blocks = {pin.spec_id: block for pin in compiled if (block := pin.block) is not None}
    # A compiled pin has its stored definition, as a shown part does.
    definitions = {pin.spec_id: pin.definition for pin in compiled}
    held = {
        **{
            spec_id: PinSource(
                block=dict(block),
                answer=dict(part) if (part := block.get(ANSWER_ENTRY_KEY)) else None,
                definition=definitions.get(spec_id),
            )
            for spec_id, block in compiled_blocks.items()
            if spec_id not in shown
        },
        **shown,
    }
    held |= {
        spec_id: _found_source(block) for spec_id, block in found.items() if spec_id not in held
    }
    rivalled = shown.keys() & (compiled_blocks.keys() | found.keys()) | (
        compiled_blocks.keys() & found.keys()
    )
    earlier = earlier_blocks()
    for spec_id in rivalled:
        source = held[spec_id]
        if spec_id in shown:
            holder = source.spec_block(spec_id, earlier)
            block = standing_block(
                holder, found.get(spec_id), compiled=compiled_blocks.get(spec_id)
            )
        else:
            holder = compiled_blocks[spec_id]
            block = standing_block(holder, found.get(spec_id))
        if block is not holder and block is not None:
            read = _found_source(block)
            held[spec_id] = source.model_copy(
                update={
                    "block": dict(block),
                    "earlier_turn": False,
                    "answer": source.answer or read.answer,
                    "definition": source.definition or read.definition,
                }
            )
        elif held[spec_id].definition is None:
            # A definition is dfo-apis' one record for the id, so a rival's can stand beside the
            # holder's scope content.
            rival = _found_source(found[spec_id]) if spec_id in found else None
            definition = (rival.definition if rival is not None else None) or definitions.get(
                spec_id
            )
            if definition is not None:
                held[spec_id] = source.model_copy(update={"definition": definition})
    return held
