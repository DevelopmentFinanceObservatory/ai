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
    """The spec block a retrieval of the pin `spec_id` reads its `include` against
    (`licensed_include`): for a windowed copy in `copies` (`WINDOWED_PINS_SLOT`), the
    block of the pin it was copied from; otherwise the pin's own, from `blocks`,
    the blocks on record. Admission (`harness.agents.planner.submit.chain._window_pins`) and
    discovery (`harness.pipeline.translation.discovery`) both resolve it here. `None` where neither
    is on record."""
    copy = copies.get(spec_id)
    origin = copy.windowed_from if copy is not None else spec_id
    source = blocks.get(origin)
    return source.spec_block(origin) if source is not None else None


def save_found_sources(state: SessionState, blocks: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold `blocks`, by spec_id, beside the found sources' blocks already held
    (`with_blocks`)."""
    FOUND_SOURCES_SLOT.write(state, with_blocks(FOUND_SOURCES_SLOT.read(state), blocks))


# The key a found block carries for the `plan_revision` of the discovery search
# that wrote its rows
# (`harness.pipeline.translation.discovery.discover_source.build_discover_source`). A found block a
# scope read answered carries none.
FOUND_BY_BLOCK_KEY = "_found_by"

# The key a found block carries, `True`, when its rows are ones no discovery
# search recorded: those of a block the planner was shown, a compile, or another
# block so marked, held by a scope read or the price gate (`save_read_sources`).
# A later discovery search leaves them (`save_searched_sources`).
READ_ROWS_BLOCK_KEY = "_rows_read"

# The key a found block carries for the definition dfo-apis stores for its dataset, as
# translation's discovery read it beside a `definite` answer
# (`harness.pipeline.translation.discovery.discover_source.found_blocks`). A found
# source is held with it, and with the `/v2` part its block keeps, as a compiled pin is
# (`held_blocks`), so its prices and measure read as a shown part's do.
DEFINITION_BLOCK_KEY = "_definition"

# The keys a spec block carries for the search answer that served it rather
# than for the series its spec_id names: the source constraints the part was
# asked with, the entity rows it bound (`harness.pipeline.answer_digest`), the sets a
# scope switch kept (`harness.plan.search.envelope.with_switched_names`),
# the draft whose search found it (`FOUND_BY_BLOCK_KEY`), and whether no search
# recorded those rows (`READ_ROWS_BLOCK_KEY`).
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
    """The block read for one spec_id that an entry holds as `holder`, where
    `rivals`, blocks a search or a scope read answered, and `compiled`, the
    block of a compile, are held for the same spec_id. `holder` itself, the
    same object, when it stands; `None` when every block is `None`.

    Every reader that meets two blocks of one spec_id decides by this rule
    (`with_blocks`, `held_sources`):

    - One spec_id names one series, so its blocks differ in what they say
      about its scope choices (`_scope_rank`): stated, then none where
      Search counts it no other way, then unread (`SCOPE_UNREAD_BLOCK_KEY`).
      The block saying most stands: `holder`'s on a tie, then `compiled`'s,
      then each of `rivals` in order.
    - Only the scope content moves. `holder` keeps the record of the answer
      that served it (`SHOWING_KEYS`, and the warnings its entry holds
      beside the block), and no other block's record moves to it.
    - The axes a block marks as the planner's (`PLANNER_AXES_BLOCK_KEY`) say
      who settled the scope choices it states, so they move with a search's
      or a read's choices. A compile's marks name the axes alignment moved
      for the pin it was compiled from, so a compile standing for `holder`
      keeps `holder`'s marks, and the user's or Search's choices on those
      axes are not read as the planner's.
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
    """How much `block` says about its spec_id's scope choices: 2 where it states
    them, 1 where it states none and is not marked, as a series Search counts
    no other way, 0 where it is marked unread (`SCOPE_UNREAD_BLOCK_KEY`), and
    -1 where it is absent."""
    if block is None:
        return -1
    if block.get(SCOPE_UNREAD_BLOCK_KEY):
        return 0
    return 2 if states_scope_choices(block) else 1


def with_blocks(
    held: Mapping[str, Mapping[str, Any]], blocks: Mapping[str, Mapping[str, Any]]
) -> dict[str, Mapping[str, Any]]:
    """`held`, spec blocks by spec_id, with each of `blocks`, a newer answer,
    held for its spec_id: the newer answer holds it, and the held block's
    scope content stands where it says more (`standing_block`). A held
    block `blocks` does not answer is kept as the same object: writers
    replace a block whole, so the shared object stays as stored."""
    return {
        **held,
        **{
            spec_id: dict(standing_block(block, held.get(spec_id)))
            for spec_id, block in blocks.items()
        },
    }


def _found_source(block: Mapping[str, Any]) -> PinSource:
    """A found source's entry: its block, with the `/v2` part the block keeps when that is
    a part, stating its `status`, and the definition discovery read for its dataset
    (`DEFINITION_BLOCK_KEY`)."""
    part = block.get(ANSWER_ENTRY_KEY)
    definition = block.get(DEFINITION_BLOCK_KEY)
    return PinSource(
        block=dict(block),
        answer=dict(part) if isinstance(part, Mapping) and part.get("status") else None,
        definition=dict(definition) if isinstance(definition, Mapping) else None,
    )


def compile_warnings(state: SessionState) -> dict[CompileKey, tuple[str, ...]]:
    """The warning codes `ALIGNED_PIN_WARNINGS_STATE_KEY` holds, by compile; empty when unset.

    An entry stored in a shape `CompileWarnings` rejects is left out, and the
    omission is logged; its compile is then read as one held before the slot
    existed.
    """
    entries = valid_entries(
        ALIGNED_PIN_WARNINGS_SLOT.read(state),
        CompileWarnings,
        logger=logger,
        state_key=ALIGNED_PIN_WARNINGS_STATE_KEY,
    )
    return {entry.key: entry.warnings for entry in entries}


def held_sources(state: SessionState) -> dict[str, PinSource]:
    """The spec block on record for each spec_id `state` holds one for: the datasets
    the planner was shown (`PIN_SOURCES_SLOT`), then each compiled pin's
    (`AlignedPin.block`) the planner was not shown, then each source
    translation's discovery found or a scope read answered (`FOUND_SOURCES_SLOT`)
    that neither holds.

    Read for what a spec_id is, its identity, years and codes, which every
    holder of the spec_id shares. A compiled pin's or found source's entry
    states that block alone, so nothing about how the pin was chosen is read
    from it. Where several hold a block for one spec_id, the entry is the
    first of them and its block the one `standing_block` reads: a shown
    entry keeps what it records of the showing, and reads the scope content
    of a compiled or found block that says more about its scope choices.
    Only the spec_ids held more than once are ranked.
    """
    return held_blocks(
        PIN_SOURCES_SLOT.read(state), aligned_pins(state), FOUND_SOURCES_SLOT.read(state)
    )


def held_blocks(
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    found: Mapping[str, Mapping[str, Any]],
) -> dict[str, PinSource]:
    """`held_sources` of a state whose `PIN_SOURCES_SLOT` are `shown`, whose
    `aligned_pins` are `compiled` and whose `FOUND_SOURCES_SLOT` are `found`."""
    compiled = tuple(compiled)
    compiled_blocks = {pin.spec_id: block for pin in compiled if (block := pin.block) is not None}
    # A pin dfo-apis stored as a `/v2` dataset holds its part and stored definition, as a
    # shown part does.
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
            # A definition is dfo-apis' record of the dataset, one for its id, so a
            # rival block's stands beside the holder's scope content.
            rival = _found_source(found[spec_id]) if spec_id in found else None
            definition = (rival.definition if rival is not None else None) or definitions.get(
                spec_id
            )
            if definition is not None:
                held[spec_id] = source.model_copy(update={"definition": definition})
    return held
