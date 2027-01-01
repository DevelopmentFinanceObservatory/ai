"""The price gate of a card change."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from harness.cards.units.card import (
    FACET_KEYS,
    ConversationBlocks,
    UnitCard,
    converted_unit,
    select_entry,
    stored_block,
)
from harness.cards.units.moves import ChangeMove, UnitMove, retitled
from harness.cards.units.offer import ref_unit, served_unit, unit_words
from harness.cards.units.price_decisions import decided, decision_keys, merged_decisions
from harness.cards.units.series import default_entry, facet_ref
from harness.cards.units.switch import UnitRefused, resubmit_unit
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.window_copy import EDIT_ARG, edit_arg, read_as_stored
from harness.plan.search.dataset_definition import (
    DefinitionNotReadError,
    currency_items,
    read_currency_offer,
    stored_definition,
)
from harness.plan.state.plan_slots import WindowedPin
from harness.studio.edit.reads import DefaultedPart, Read, carried_edit, default_of, read_again
from harness.studio.edit.titles import changed_meta, changed_title, shown_labels, unit_said
from harness.studio.translate.fatal import failure_detail
from harness.studio.translate.recording import RecordingExecutor
from harness.turn.conversation.state import ConversationState
from harness.turn.price_gate import (
    PartRead,
    edited_money,
    hold_edited_unit,
    part_unit,
    serve_part,
)
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_DEFAULTS_KEY,
)
from harness.turn.slots.units import ShownMoney, held_currency_offers
from harness.wire.units import PlacesChange, UnitChoice, WindowChange

logger = logging.getLogger(__name__)

UNIT_UNCHANGED = "The card is unchanged."
# For a redraw whose data counts another source, method or unit than the card did.
OTHER_BASIS = "The data for that choice is counted another way."
# For a sum that would add two units, sources or methods together.
MIXED_BASIS = "The data for that choice is counted more than one way, so it cannot be totalled."
UNTYPED_CARD = "The card's stored chart names no type it can be drawn again as."


async def read_change(
    surface: ToolSurface, move: UnitMove | ChangeMove, conversation: ConversationState
) -> Read | UnitRefused:
    """What `move` fetches, read through the price gate. A card drawing route 5's copy of its spec
    reads a new unit's spec under that copy's places, open roles and window, and is refused where
    no definition can be read.
    """
    if isinstance(move, ChangeMove):
        return Read(
            spec_id=move.card.spec_id,
            edit=edit_arg(move.edit),
            specs={},
            readings=[],
            phrase=f"for {move.words}",
            dataset=move.edit.base,
        )
    carried: dict[str, Any] | None = None
    if move.card.dataset_id is not None:
        drawn = await _drawn_definition(conversation, move.card.dataset_id)
        if drawn is None:
            return UnitRefused(
                code=None,
                reason="The places and years this card shows were not read.",
                retryable=False,
            )
        carried = carried_edit(drawn)
    words = unit_words(move.unit, move.offer)
    resubmitted = await resubmit_unit(
        surface,
        reading=move.reading,
        block=move.block,
        unit=move.unit.model_dump(mode="json", exclude_none=True),
        label=move.title,
        currencies=conversation.held_currencies(),
        facets=move.card.facets,
    )
    if isinstance(resubmitted, UnitRefused):
        return resubmitted
    if (
        resubmitted.spec_id not in conversation.held_currencies()
        and (currencies := await read_currency_offer(resubmitted.spec_id)) is not None
    ):
        conversation.turn.currencies = {
            **conversation.turn.currencies,
            resubmitted.spec_id: currency_items(currencies),
        }
    return Read(
        spec_id=resubmitted.spec_id,
        edit=carried,
        specs={resubmitted.spec_id: dict(resubmitted.spec)},
        readings=read_again(move, resubmitted),
        phrase=f"in {words[:1].lower()}{words[1:]}",
    )


async def _drawn_definition(
    conversation: ConversationState, dataset_id: str
) -> Mapping[str, Any] | None:
    """The definition of the copy a card draws, `None` with a warning where neither the record nor
    route 6 has it.
    """
    if (held := conversation.held_definition(dataset_id)) is not None:
        return held
    try:
        return await stored_definition(dataset_id)
    except DefinitionNotReadError as exc:
        logger.warning(
            "unit change refused: the definition of %s was not read (%s)", dataset_id, exc.code
        )
        return None


def _price_view(conversation: ConversationState) -> dict[str, Any]:
    """The earlier turns' decisions and links, and the open turn's."""
    return {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state() or {},
        ORCHESTRATOR_PRICE_DECISIONS_KEY: dict(conversation.turn.price_decisions),
        ORCHESTRATOR_UNIT_DEFAULTS_KEY: dict(conversation.turn.unit_defaults),
        ORCHESTRATOR_CURRENCIES_KEY: dict(conversation.turn.currencies),
        ORCHESTRATOR_SPECS_KEY: {},
    }


def changed_money(
    conversation: ConversationState, move: UnitMove | ChangeMove, read: Read
) -> list[ShownMoney]:
    if isinstance(move, UnitMove):
        return [ShownMoney(unit=move.unit)]
    part = read.part.spec_id if read.part is not None else move.card.spec_id
    block = stored_block(conversation.turn.specs, conversation.turns, part)
    if read.served is not None:
        unit: UnitChoice | None = UnitChoice.model_validate(read.served.link["unit"])
    else:
        unit = served_unit(block) if block else None
    if unit is None:
        return []
    change = move.change
    years = (change.start_year, change.end_year) if isinstance(change, WindowChange) else move.drawn
    return [edited_money(_price_view(conversation), PartRead(part, block=block), unit, years).shown]


async def gated_fetch(
    surface: ToolSurface,
    recorder: RecordingExecutor,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    card: Any,
    read: Read,
    facets: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], Read] | str:
    """The `get_data` answer for `move`, with `read` naming the series that served it, or the
    sentence the user reads for a refusal.

    A unit change decides the unit as the user's, for the new spec and the card's. Any other change
    keeps the unit the card draws. Its edit is of the dataset the card draws, so earlier edits stay.
    `facets` join the edit's `set`, so the data API elects none again.
    """
    blocks = ConversationBlocks(conversation.turn.specs, conversation.turns, None)

    def block_of(spec_id: str) -> Mapping[str, Any] | None:
        return read.specs.get(spec_id) or blocks.get(spec_id)

    view = _price_view(conversation)
    part_facets = dict(facets) if facets else None
    dataset = read.dataset or read.spec_id
    # A series read under a change's edit, by the dataset the edit is of.
    drawn_from: dict[str, str] = {}
    own = None
    if isinstance(move, UnitMove):
        part = read.spec_id
        part_block = block_of(part)
        keys = decision_keys(
            [move.card.spec_id, part],
            block_of,
            conversation.unit_defaults(),
            definition_of=conversation.held_definition,
        )
        view[ORCHESTRATOR_PRICE_DECISIONS_KEY] = merged_decisions(
            view[ORCHESTRATOR_PRICE_DECISIONS_KEY],
            {key: decided(move.unit, source="user") for key in keys},
        )
    elif (held := default_of(conversation, move.card.spec_id)) is not None:
        link, part_block, _ = held
        part = dataset = str(link["part"])
        own = UnitChoice.model_validate(link["unit"])
        # The card draws the series under its earlier edits, so the change's edit is of that
        # dataset.
        drawn_from = {move.card.spec_id: read.dataset} if read.dataset else {}
        linked = link.get("facets")
        part_facets = (
            {
                FACET_KEYS.get(axis, axis): facet_ref(facet).removeprefix("dcid:")
                for axis, facet in linked.items()
            }
            if linked
            else None
        )
    else:
        part = move.card.spec_id
        part_block = stored_block(conversation.turn.specs, conversation.turns, part)
        own = served_unit(part_block) if part_block else None
    if isinstance(move, ChangeMove) and own is not None:
        hold_edited_unit(view, PartRead(part, block=part_block), own)
    part_facets = _decision_unit_facets(view, part, part_block, part_facets)
    args = card.fetch_args(dataset, edit=_with_facets(read.edit, part_facets))
    copies: list[WindowedPin] = []

    async def stored(sent: dict[str, Any]) -> dict[str, Any]:
        return await recorder(tool="get_data", args=sent)

    async def get_data(sent: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        if EDIT_ARG in sent and (base := drawn_from.get(str(sent["spec_id"]))) is not None:
            sent = {**sent, "spec_id": base}
        data, copy = await read_as_stored(sent, stored)
        if copy is not None:
            copies.append(copy)
        return data

    gated = await serve_part(
        view,
        part=part,
        block=part_block,
        args=args,
        surface=surface,
        get_data=get_data,
        block_of=block_of,
        decides=False,
    )
    if gated.refusal is not None:
        # The refusal's message is written for a model, so it goes to the log alone.
        logger.info(
            "card change refused (%s): %s", gated.refusal.get("code"), gated.refusal.get("refusal")
        )
        return failure_detail(gated.refusal)
    if gated.error is not None:
        raise gated.error
    assert gated.data is not None
    copy = copies[-1] if copies else None
    if gated.served is None:
        spec_id = read.spec_id if isinstance(move, ChangeMove) else part
        return gated.data, replace(
            read, spec_id=spec_id, edit=args.get(EDIT_ARG), dataset=dataset, copy=copy
        )
    unit = UnitChoice.model_validate(gated.served.link["unit"])
    entry = gated.entry.get("unit_served") or {
        **default_entry(part_block or {}, unit, currencies=held_currency_offers(view)),
        "source": "user",
    }
    specs = {**read.specs, **view[ORCHESTRATOR_SPECS_KEY]}
    return gated.data, replace(
        read,
        spec_id=gated.served.spec_id,
        edit=args.get(EDIT_ARG),
        dataset=None,
        copy=copy,
        specs=specs,
        part=DefaultedPart(part, entry, part_facets),
        served=gated.served,
    )


def _with_facets(
    edit: Mapping[str, Any] | None, facets: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """`edit` with `facets` joined to its `set`. A facet the edit sets itself is kept."""
    if not facets:
        return dict(edit) if edit else None
    edit_set = dict((edit or {}).get("set") or {})
    edit_set["facets"] = {**facets, **(edit_set.get("facets") or {})}
    return {**(edit or {}), "set": edit_set}


def _decision_unit_facets(
    view: dict[str, Any],
    part: str,
    block: Mapping[str, Any] | None,
    facets: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """`facets` less the unit axis when a decision names another unit, so that the decision picks
    it. Otherwise the axis is kept, so the data API elects no other. A converted unit is no facet
    and is left out.
    """
    if not facets or "unit" not in facets:
        return facets
    if converted_unit(facet_ref(facets["unit"])) is not None:
        return {axis: facet for axis, facet in facets.items() if axis != "unit"} or None
    decision = part_unit(view, PartRead(part, block=block), readable=False).decision or {}
    held = decision.get("unit") if decision.get("source") in ("user", "default") else None
    if not held:
        return facets
    if ref_unit(facet_ref(facets["unit"])) == UnitChoice.model_validate(held):
        return facets
    return {axis: facet for axis, facet in facets.items() if axis != "unit"} or None


def gated_card(card: UnitCard, read: Read, block_of: Callable[[str], Any]) -> UnitCard:
    """The unit facet `card` was drawn in is dropped when the unit read is another."""
    served = (
        UnitChoice.model_validate(read.served.link["unit"])
        if read.served is not None
        else served_unit(block)
        if (block := block_of(read.spec_id))
        else None
    )
    facets = card.facets
    if facets and "unit" in facets and served is not None and ref_unit(facets["unit"]) != served:
        facets = {axis: ref for axis, ref in facets.items() if axis != "unit"} or None
    return replace(card, spec_id=read.spec_id, dataset_id=drawn_by(read), facets=facets)


def drawn_by(read: Read) -> str | None:
    """The dataset a card redrawn on `read` draws, `None` where that is its spec."""
    drawn = read.copy.spec_id if read.copy is not None else read.dataset
    return drawn if drawn is not None and drawn != read.spec_id else None


def served_words(unit_served: Mapping[str, Any]) -> str:
    """Such as "served in constant 2024 US dollars"."""
    label = str(unit_served.get("label") or "")
    return f"served in {label[:1].lower()}{label[1:]}"


def redrawn_intent(
    stored: Mapping[str, Any],
    frame_ref: Any,
    move: UnitMove | ChangeMove,
    *,
    family: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], Callable[[str, str], str | None]]:
    """The intent `move` redraws its card from, and how it rewrites each word of the card's meta,
    `None` dropping it.

    apis names a summed retrieval's series by its family ref, `dcid:<spec_id>`, so a `stat_var`
    entry naming the old spec (`family`) must name the new one. A change of places names them in its
    role's `select` entry alone, even where another role names the same place.
    """
    intent = {**stored, "frame_ref": frame_ref}
    select = intent.get("select")
    old_spec, new_spec = family or (None, None)
    if isinstance(select, Mapping) and isinstance(old_spec, str) and isinstance(new_spec, str):
        named = select.get("stat_var")
        if named is not None:
            reselected = _reselected(named, {old_spec}, [new_spec])
            intent["select"] = {**select, "stat_var": reselected}
    title = stored.get("title")
    match move:
        case UnitMove():

            def retitle(text: str) -> str:
                return retitled(text, old=move.served, new=move.unit, offer=move.offer)

            if isinstance(title, str):
                intent["title"] = retitle(title)

            def rewrite(_name: str, text: str) -> str | None:
                return retitle(text)

        case ChangeMove(change=WindowChange()):
            intent["title"] = changed_title(title, move)
            rewrite = functools.partial(
                changed_meta,
                shown=shown_labels(move),
                unit=unit_said(move),
                summed=move.card.total is not None,
            )
        case ChangeMove(change=PlacesChange() as change):
            places = next(p for p in move.offer.places or () if p.role == change.role)
            old = {o.id for o in places.chosen}
            select = intent.get("select")
            if isinstance(select, Mapping):
                # A select is keyed by the frame's columns, so a flow role's places are under its
                # party column.
                entry = select_entry(select, change.role)
                intent["select"] = {
                    key: _reselected(value, old, change.entities) if key == entry else value
                    for key, value in select.items()
                }
            intent["title"] = changed_title(title, move)
            rewrite = functools.partial(
                changed_meta,
                shown=shown_labels(move),
                unit=unit_said(move),
                summed=move.card.total is not None,
            )
    return intent, rewrite


def _reselected(value: Any, old: set[str], new: list[str]) -> Any:
    values = value if isinstance(value, list) else [value]
    if not any(isinstance(v, str) and v.removeprefix("dcid:") in old for v in values):
        return value
    marked = any(isinstance(v, str) and v.startswith("dcid:") for v in values)
    named = [f"dcid:{ref}" if marked else ref for ref in new]
    return named if isinstance(value, list) or len(named) > 1 else named[0]


def changed_card(move: UnitMove | ChangeMove, read: Read) -> UnitCard:
    """A unit change drops the unit it was drawn in from its bound facets."""
    facets = move.card.facets
    if isinstance(move, UnitMove) and facets:
        facets = {axis: ref for axis, ref in facets.items() if axis != "unit"} or None
    places = move.places if isinstance(move, ChangeMove) else move.card.places
    return replace(
        move.card, spec_id=read.spec_id, dataset_id=drawn_by(read), places=places, facets=facets
    )
