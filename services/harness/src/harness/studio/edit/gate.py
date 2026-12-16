"""The price gate of a card change: the part a change reads, the fetch it gates, and the redrawn intent."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from harness.cards.units.card import ConversationBlocks, UnitCard, select_entry, stored_block
from harness.cards.units.card_edit import card_read
from harness.cards.units.moves import ChangeMove, UnitMove, retitled
from harness.cards.units.offer import ref_unit, served_unit, unit_words
from harness.cards.units.price_decisions import decided, decision_keys, merged_decisions
from harness.cards.units.series import default_entry, facet_ref
from harness.cards.units.switch import UnitRefused, resubmit_unit
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.window_copy import WindowNotCopiedError, read_as_stored, uncopied
from harness.plan.search.dataset_definition import currency_items, read_currency_offer
from harness.studio.edit.reads import DefaultedPart, Read, default_of, read_again
from harness.studio.edit.titles import changed_meta, changed_title, shown_labels, unit_said
from harness.studio.translate.fatal import failure_detail
from harness.studio.translate.recording import RecordingExecutor
from harness.turn.conversation.state import ConversationState
from harness.turn.price_gate import PartRead, part_unit, serve_part
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_DEFAULTS_KEY,
)
from harness.turn.slots.units import held_currency_offers
from harness.wire.units import PlacesChange, UnitChoice, WindowChange

logger = logging.getLogger(__name__)

# What a closing message says before the reason for a change that did not land.
UNIT_UNCHANGED = "The card is unchanged."
# The closing sentence of a redraw whose data counts another source, method or
# unit than the card did, which binding the card's facets rules out.
OTHER_BASIS = "The data for that choice is counted another way."
# The step and closing sentence of a sum whose new retrieval holds two units,
# sources or methods, which the sum would add together.
MIXED_BASIS = "The data for that choice is counted more than one way, so it cannot be totalled."
# The step and closing sentence of a card whose stored chart names no chart type,
# which its redraw is decided as.
UNTYPED_CARD = "The card's stored chart names no type it can be drawn again as."


async def read_change(
    surface: ToolSurface, move: UnitMove | ChangeMove, conversation: ConversationState
) -> Read | UnitRefused:
    """What `move` fetches, each read through the price gate (`gated_fetch`):
    a unit change resubmits the card's spec in the new unit, with the route 7
    currencies `conversation` holds (`ConversationState.held_currencies`), and keeps
    the card's scope, and the currencies dfo-apis converts the new dataset to
    (`read_currency_offer`) join the open turn's (`TurnDraft.currencies`) unless the
    conversation holds them, so the redrawn card offers them; a change of years or
    places reads the card's spec over its new scope."""
    if isinstance(move, ChangeMove):
        return Read(
            spec_id=move.card.spec_id,
            scope=move.scope,
            specs={},
            readings=[],
            phrase=f"for {move.words}",
        )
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
        scope=move.card.scope,
        specs={resubmitted.spec_id: dict(resubmitted.spec)},
        readings=read_again(move, resubmitted),
        phrase=f"in {words[:1].lower()}{words[1:]}",
    )


def _price_view(conversation: ConversationState) -> dict[str, Any]:
    """The session state the price gate reads for a card change in
    `conversation`: the earlier turns' decisions and links (the prior
    ledger), and the open turn's, with the route 7 currencies it read
    (`harness.turn.slots.units.held_currency_offers`)."""
    return {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state() or {},
        ORCHESTRATOR_PRICE_DECISIONS_KEY: dict(conversation.turn.price_decisions),
        ORCHESTRATOR_UNIT_DEFAULTS_KEY: dict(conversation.turn.unit_defaults),
        ORCHESTRATOR_CURRENCIES_KEY: dict(conversation.turn.currencies),
        ORCHESTRATOR_SPECS_KEY: {},
    }


async def gated_fetch(
    surface: ToolSurface,
    recorder: RecordingExecutor,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    card: Any,
    read: Read,
    facets: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], Read] | str:
    """The `get_data` answer for `move`, a change of `card`, read through the
    price gate (`harness.turn.price_gate.serve_part`), which follows the decision
    on the prices of the part the card is drawn on.

    A unit change reads the spec Search answered in the unit (`read`), the
    unit picked decided `user` for it and for the card's spec first, as the
    change's record writes it (`ConversationState.user_prices`). A change of
    years or places reads the card's own spec, or the part a default's
    series stood for, over the series' facets (`ConversationState.unit_defaults`),
    and decides nothing. A scope reads route 5's copy of that dataset under the
    edit it writes (`harness.cards.units.card_edit.card_read`), as stored
    (`harness.pipeline.window_copy.read_as_stored`). Returns the answer with `read`
    naming the series that served it, or the sentence the user reads for
    the gate's refusal (`failure_detail`)."""
    blocks = ConversationBlocks(conversation.turn.specs, conversation.turns, None)

    def block_of(spec_id: str) -> Mapping[str, Any] | None:
        return read.specs.get(spec_id) or blocks.get(spec_id)

    view = _price_view(conversation)
    part_facets = dict(facets) if facets else None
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
        part = str(link["part"])
        linked = link.get("facets")
        part_facets = dict(linked) if linked else None
    else:
        part = move.card.spec_id
        part_block = stored_block(conversation.turn.specs, conversation.turns, part)
    part_facets = _decision_unit_facets(view, part, part_block, part_facets)
    args = card.fetch_args(part, read.scope, facets=part_facets)

    async def stored(sent: dict[str, Any]) -> dict[str, Any]:
        return await recorder(tool="get_data", args=sent)

    async def get_data(sent: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        # A change of years or places reads the dataset's copy under them: the card's
        # scope written as route 5's edit (`card_read`), read as stored
        # (`read_as_stored`).
        try:
            edited = await card_read(sent, conversation.held_definition(str(sent["spec_id"])))
        except WindowNotCopiedError as exc:
            return uncopied(exc)
        data, _ = await read_as_stored(edited, stored)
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
        # The user reads the sentence for the refusal's code; its message,
        # written for a model, goes to the log, as `refused` does.
        logger.info(
            "card change refused (%s): %s", gated.refusal.get("code"), gated.refusal.get("refusal")
        )
        return failure_detail(gated.refusal)
    if gated.error is not None:
        raise gated.error
    assert gated.data is not None
    if gated.served is None:
        return gated.data, replace(read, spec_id=part, scope=args.get("scope"))
    unit = UnitChoice.model_validate(gated.served.link["unit"])
    entry = gated.entry.get("unit_served") or {
        **default_entry(part_block or {}, unit, currencies=held_currency_offers(view)),
        "source": "user",
    }
    specs = {**read.specs, **view[ORCHESTRATOR_SPECS_KEY]}
    return gated.data, replace(
        read,
        spec_id=gated.served.spec_id,
        scope=gated.served.scope,
        specs=specs,
        part=DefaultedPart(part, entry, part_facets),
        served=gated.served,
    )


def _decision_unit_facets(
    view: dict[str, Any],
    part: str,
    block: Mapping[str, Any] | None,
    facets: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """`facets`, the facets a change reads `part` over, less the unit axis
    when the part holds a `user` or `default` decision in another unit than
    that axis names (`harness.turn.price_gate.part_unit` over `view`), so
    the decision picks the unit the gate reads it in. A unit axis in the
    unit decided, or on a part no such decision holds, is kept, so the
    data API elects no other."""
    if not facets or "unit" not in facets:
        return facets
    decision = part_unit(view, PartRead(part, block=block), None).decision or {}
    held = decision.get("unit") if decision.get("source") in ("user", "default") else None
    if not held:
        return facets
    if ref_unit(facet_ref(facets["unit"])) == UnitChoice.model_validate(held):
        return facets
    return {axis: facet for axis, facet in facets.items() if axis != "unit"} or None


def gated_card(card: UnitCard, read: Read, block_of: Callable[[str], Any]) -> UnitCard:
    """`card` redrawn on `read`, what the price gate read for the change: its
    spec and scope, the unit facet it was drawn in dropped when the unit
    read is another (the series' link's, else the unit `read`'s block is
    served in)."""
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
    return replace(card, spec_id=read.spec_id, scope=read.scope, facets=facets)


def served_words(unit_served: Mapping[str, Any]) -> str:
    """A `unit_served` entry in words for a change's record: "served in
    constant 2024 US dollars"."""
    label = str(unit_served.get("label") or "")
    return f"served in {label[:1].lower()}{label[1:]}"


def redrawn_intent(
    stored: Mapping[str, Any],
    frame_ref: Any,
    move: UnitMove | ChangeMove,
    *,
    family: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], Callable[[str, str], str | None]]:
    """The intent `move` redraws its card from, on `frame_ref`, and how it
    rewrites each word of the card's meta, by name (`None` drops it).

    `family` is the spec the old retrieval was served under and the spec the
    new one is. apis names a summed retrieval's series by its family ref,
    `dcid:<spec_id>` of that spec (`data_mcp.frames.parse.holds_family_ref`),
    so a `stat_var` entry naming the old one names the
    new one, which the new frame holds in its place.

    A unit change names the new unit in the title and the meta where they
    named the old (`harness.cards.units.moves.retitled`, built from the unit offer's
    own words). A change of years or places builds the title again from its
    parts (`changed_title`) and drops the model's meta words that may name
    the old years or places (`changed_meta`). A change of places names the
    new places in the role's own `select` entry where it named the role's old
    ones (`_reselected`); an entry of another role keeps its places, even one
    naming the same place, since the new frame keeps that role's places. The
    window, order and change are the stored ones: `decide` works them out on
    the new frame (`_redrawn_edit`)."""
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
                # A select is keyed by the frame's columns, so a flow role's
                # places sit under its party column.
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
    """`value`, a `select` entry, naming the places `new` where it names any of
    `old`, the places a role showed: a list for a list or several places, in
    the entry's own `dcid:` form."""
    values = value if isinstance(value, list) else [value]
    if not any(isinstance(v, str) and v.removeprefix("dcid:") in old for v in values):
        return value
    marked = any(isinstance(v, str) and v.startswith("dcid:") for v in values)
    named = [f"dcid:{ref}" if marked else ref for ref in new]
    return named if isinstance(value, list) or len(named) > 1 else named[0]


def changed_card(move: UnitMove | ChangeMove, read: Read) -> UnitCard:
    """The card `move` redraws, reading `read`'s spec over its scope. A unit
    change drops the unit the card was drawn in from its bound facets, which
    the new card's own drawn facets replace (`encoded`)."""
    facets = move.card.facets
    if isinstance(move, UnitMove) and facets:
        facets = {axis: ref for axis, ref in facets.items() if axis != "unit"} or None
    return replace(move.card, spec_id=read.spec_id, scope=read.scope, facets=facets)
