"""The unit, years and places moves an edit applies, their refusals, and the retitling for a new
unit.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from common.apis.edit import DatasetEdit
from common.mcp.refusal import render_validation_errors_without_input
from common.reading.lists import joined
from common.reading.periods import span_words
from pydantic import ValidationError

from harness.cards.records.text import SearchReading
from harness.cards.units.card import (
    CARD_UNIT_KEY,
    UnitCard,
    bound_facets,
    chosen_places,
    drawn_places,
    stored_block,
    year,
)
from harness.cards.units.changes import (
    card_changes,
    card_unit_change,
    drawn_set,
    window_include,
)
from harness.cards.units.offer import offered_unit_refusal, unit_words
from harness.cards.units.place_options import (
    PlaceOptionsReader,
    PlacesNotServedError,
    PlacesRefusedError,
    PlacesUnavailableError,
    RolePlaces,
    drawn_dataset,
    picked_edit,
    read_role_places,
)
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.wire.cards import CompositionManifest
from harness.wire.units import (
    ApplyChange,
    ApplyUnit,
    CardChanges,
    PlacesChange,
    UnitChoice,
    UnitOffer,
    UnitPrices,
    WindowChange,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnitMove:
    """`reading` is the newest of the card's spec, `None` when there is none."""

    component_id: str
    title: str
    card: UnitCard
    served: UnitChoice
    unit: UnitChoice
    offer: UnitOffer
    block: dict[str, Any]
    reading: SearchReading | None


UNIT_STALE_NOTE = "This card has changed since its unit menu opened, so nothing changed."
UNIT_GONE_NOTE = "This card is no longer on the canvas, so nothing changed."
UNIT_UNOFFERED = ("unit_not_offered", "This card's unit cannot change.")


def _admitted(
    composition: CompositionManifest | None,
    components: Mapping[str, Mapping[str, Any]],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    component_id: str,
    spec_id: str | None,
    *,
    stale: str,
    unoffered: tuple[str, str],
) -> tuple[UnitCard, dict[str, Any], Mapping[str, Any], str] | tuple[str, str]:
    """What a change reads of card `component_id`, or its refusal's constraint and detail. A card
    off the canvas, or reading a spec other than `spec_id`, is stale. One that kept nothing a
    change reads is `unoffered`.
    """
    blocks = composition.blocks if composition is not None else []
    on_canvas = next((b for b in blocks if b.component_id == component_id), None)
    if on_canvas is None:
        return "scope_choice_stale", UNIT_GONE_NOTE
    entry = components.get(component_id) or {}
    card = UnitCard.from_json(entry.get(CARD_UNIT_KEY))
    if card is None:
        return unoffered
    if spec_id is not None and card.spec_id != spec_id:
        return "scope_choice_stale", stale
    block = stored_block(turn_specs, turns, card.spec_id)
    if block is None:
        return unoffered
    return card, block, entry, str(entry.get("title") or on_canvas.title or "The card")


def unit_move(
    composition: CompositionManifest | None,
    components: Mapping[str, Mapping[str, Any]],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    turn_readings: list[dict[str, Any]],
    pick: ApplyUnit,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitMove | tuple[str, str]:
    """The change, or its refusal's constraint and detail. `pick.turn` plays no part."""
    held = _admitted(
        composition,
        components,
        turn_specs,
        turns,
        pick.component_id,
        pick.spec_id,
        stale=UNIT_STALE_NOTE,
        unoffered=UNIT_UNOFFERED,
    )
    if len(held) == 2:
        return held
    card, block, _, title = held
    change = card_unit_change(card, block, currencies=currencies)
    if change is None:
        return UNIT_UNOFFERED
    offer, served = change.offer, change.offer.start
    if (refused := offered_unit_refusal(offer, pick.unit)) is not None:
        return "unit_not_offered", f"That unit is not offered for this card: {refused}."
    if pick.unit == served:
        return "unit_not_offered", f"The card already shows {unit_words(served, offer)}."
    return UnitMove(
        component_id=pick.component_id,
        title=title,
        card=card,
        served=served,
        unit=pick.unit,
        offer=offer,
        block=block,
        reading=stored_reading(turn_readings, turns, card.spec_id),
    )


@dataclass(frozen=True)
class ChangeMove:
    """A change of a card's years or places the route admitted.

    `edit` is route 5's, of the dataset the card draws or, for places, of the one route 7 listed
    them for. `places` is `None` where the block's apply, and `drawn` where the fact summary states
    no years. `listed` are the places route 7 gave.
    """

    component_id: str
    title: str
    card: UnitCard
    change: WindowChange | PlacesChange
    edit: DatasetEdit
    places: dict[str, list[str]] | None
    words: str
    offer: CardChanges
    block: dict[str, Any]
    old: tuple[str, ...] = ()
    new: tuple[str, ...] = ()
    listed: RolePlaces | None = None
    drawn: tuple[int, int] | None = None


CHANGE_STALE_NOTE = "This card has changed since its menu opened, so nothing changed."
CHANGE_UNOFFERED = ("change_not_offered", "This card's years and places cannot change.")
# How `/places` refuses a card on the canvas that offers no change.
PLACES_UNOFFERED = ("scope_choice_stale", CHANGE_STALE_NOTE)


# For a deployment whose apis mounts no /v2 datasets routes. The route answers it as `/places` does,
# 503 `capability_unavailable`.
PLACES_NOT_SERVED = "places_not_served"


PLACES_UNREAD_NOTE = "The places this card can show cannot be read now."


def changeable(
    composition: CompositionManifest | None,
    components: Mapping[str, Mapping[str, Any]],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    component_id: str,
    spec_id: str | None,
    *,
    places: bool,
    unoffered: tuple[str, str] = PLACES_UNOFFERED,
) -> tuple[UnitCard, dict[str, Any], CardChanges, str] | tuple[str, str]:
    """The card with its offer, or its refusal. `places` says whether places are offered."""
    held = _admitted(
        composition,
        components,
        turn_specs,
        turns,
        component_id,
        spec_id,
        stale=CHANGE_STALE_NOTE,
        unoffered=unoffered,
    )
    if len(held) == 2:
        return held
    card, block, entry, title = held
    offer = card_changes(card, block, fact_summary=entry.get("fact_summary"), places=places)
    if offer is None:
        return unoffered
    return card, block, offer, title


async def change_move(  # noqa: PLR0911 -- one refusal per way a change cannot apply
    composition: CompositionManifest | None,
    components: Mapping[str, Mapping[str, Any]],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    conversation_id: str,
    pick: ApplyChange,
    *,
    reader: PlaceOptionsReader | None,
    listed: RolePlaces | None = None,
    definitions: Callable[[str], Mapping[str, Any] | None] = lambda _: None,
) -> ChangeMove | tuple[str, str]:
    """The places a role can change to come from `listed`, or from route 7 through `reader`. Route 7
    refusing to list them is `change_not_offered`, and failing to answer is
    `place_options_unavailable`.
    """
    held = changeable(
        composition,
        components,
        turn_specs,
        turns,
        pick.component_id,
        pick.spec_id,
        places=reader is not None,
        unoffered=CHANGE_UNOFFERED,
    )
    if len(held) == 2:
        return held
    card, block, offer, title = held
    definition = definitions(card.drawn)
    window = ((components.get(pick.component_id) or {}).get("fact_summary") or {}).get(
        "window"
    ) or {}
    first, last = year(window.get("start")), year(window.get("end"))
    drawn = (first, last) if first is not None and last is not None else None
    change = pick.change
    if isinstance(change, WindowChange):
        edit, words = _window_move(card, definition, offer, change)
        if isinstance(edit, str):
            return edit, words
        return ChangeMove(
            pick.component_id,
            title,
            card,
            change,
            edit,
            card.places,
            words,
            offer,
            block,
            drawn=drawn,
        )
    refused = _places_refusal(offer, change)
    if refused is not None:
        return refused
    assert reader is not None, "a places offer is made only with the door on"
    if listed is None:
        try:
            listed = await read_role_places(
                reader,
                dataset_id=await drawn_dataset(
                    card.drawn,
                    drawn_set(card, definition, bound_facets(card, definition)),
                    conversation_id=conversation_id,
                    component_id=pick.component_id,
                ),
                role=change.role,
                conversation_id=conversation_id,
                component_id=pick.component_id,
            )
        except PlacesNotServedError:
            return PLACES_NOT_SERVED, PLACES_UNREAD_NOTE
        except PlacesRefusedError as exc:
            return "change_not_offered", exc.told
        except PlacesUnavailableError:
            return "place_options_unavailable", PLACES_UNREAD_NOTE
    moved = _places_move(pick.component_id, title, card, block, offer, change, listed)
    return replace(moved, drawn=drawn) if isinstance(moved, ChangeMove) else moved


def _window_move(  # noqa: PLR0911 -- one refusal per way a change of years cannot apply
    card: UnitCard,
    definition: Mapping[str, Any] | None,
    offer: CardChanges,
    change: WindowChange,
) -> tuple[DatasetEdit, str] | tuple[str, str]:
    window = offer.window
    if window is None:
        return "change_not_offered", "This card's years cannot change."
    start, end = change.start_year, change.end_year
    words = span_words(start, end)
    if window.single and start != end:
        return "change_not_offered", "This card shows one year at a time."
    if start < window.first_year or end > window.last_year:
        return (
            "change_not_offered",
            f"The data runs from {window.first_year} to {window.last_year}.",
        )
    if (start, end) == (window.start_year, window.end_year):
        return "change_not_offered", f"The card already shows {words}."
    missing = set(window.missing_years or ())
    if all(year in missing for year in range(start, end + 1)):
        return "change_no_data", f"The data holds no figures for {words}."
    window = {"kind": "range", "from": start, "to": end, **window_include(definition)}
    try:
        edit = DatasetEdit.model_validate({"base": card.drawn, "set": {"window": window}})
    except ValidationError as exc:
        # The definition on record keeps a window `include` outside route 5's contract.
        logger.warning(
            "years change refused: the edit is outside route 5's contract: %s",
            render_validation_errors_without_input(exc, DatasetEdit),
        )
        return "change_not_offered", "This card's years cannot change."
    return edit, words


def _places_refusal(offer: CardChanges, change: PlacesChange) -> tuple[str, str] | None:
    """Why `change` is refused before route 7 is read."""
    places = next((p for p in offer.places or () if p.role == change.role), None)
    if places is None:
        return "change_not_offered", "The places of this card cannot change there."
    picked = list(dict.fromkeys(change.entities))
    if not places.multiple and len(picked) != 1:
        return "change_not_offered", "This card shows one place at a time."
    if places.max is not None and len(picked) > places.max:
        return "change_not_offered", f"This card can show at most {places.max} places there."
    if set(picked) == {o.id for o in places.chosen}:
        return "change_not_offered", "The card already shows those places."
    return None


def _places_move(
    component_id: str,
    title: str,
    card: UnitCard,
    block: Mapping[str, Any],
    offer: CardChanges,
    change: PlacesChange,
    listed: RolePlaces,
) -> ChangeMove | tuple[str, str]:
    places = next(p for p in offer.places or () if p.role == change.role)
    labels = {**dict(listed.places), **{o.id: o.label for o in places.chosen}}
    picked = list(dict.fromkeys(change.entities))
    if any(ref not in labels for ref in picked):
        return "change_not_offered", "That place is not offered for this card."
    kept = {**(card.labels or {}), **{ref: labels[ref] for ref in picked}}
    # Route 7's edit names the dataset it listed the places for, so a card showing one value per
    # series fetches the year its title keeps. A place with no edit is not offered.
    try:
        edit = picked_edit(listed, picked)
    except (KeyError, ValueError):
        return "change_not_offered", "That place is not offered for this card."
    new = tuple(labels[ref] for ref in picked)
    return ChangeMove(
        component_id,
        title,
        replace(card, labels=kept, shown={**drawn_places(card, block), change.role: picked}),
        change,
        edit,
        {**chosen_places(card, block), change.role: picked},
        joined(new, oxford=False),
        offer,
        dict(block),
        old=tuple(o.label for o in places.chosen),
        new=new,
        listed=listed,
    )


def stored_reading(
    turn_readings: list[dict[str, Any]], turns: list[dict[str, Any]], spec_id: str
) -> SearchReading | None:
    """The newest reading of `spec_id`, the open turn's first."""
    newest_first = [
        *reversed(turn_readings),
        *(r for turn in reversed(turns) for r in reversed(turn.get("readings") or ())),
    ]
    for stored in newest_first:
        if isinstance(stored, Mapping) and stored.get("spec_id") == spec_id:
            return SearchReading.model_validate(stored)
    return None


def unit_pattern(unit: UnitChoice, offer: UnitOffer | None) -> str:
    """A pattern of each phrase that names `unit`, to be read case-insensitively."""
    names = {currency.code: currency.name for currency in offer.currencies} if offer else {}
    name = names.get(unit.currency)
    if unit.prices is UnitPrices.CONSTANT:
        year = re.escape(str(unit.base_year))
        basis = rf"constant(?:\s+{year})?"
        priced = rf"{basis}|{year}"
        alone = rf"|(?P<alone>constant\s+{year})"
    else:
        basis = priced = "current"
        alone = ""
    currencies = [rf"(?P<code>(?-i:{re.escape(unit.currency)}))"]
    if name:
        currencies.append(rf"(?P<name>{re.escape(name)})")
    return (
        rf"(?<!\w)(?:(?:(?P<basis>{basis})\s+)?(?:{'|'.join(currencies)})"
        rf"|(?P<prices>{priced})\s+prices{alone})(?!\w)"
    )


def retitled(title: str, *, old: UnitChoice, new: UnitChoice, offer: UnitOffer) -> str:
    """`title` with each phrase that names `old` naming `new` in the same shape.

    A phrase is the currency, by code or name, after an optional price basis; a basis before
    "prices"; or "constant <base year>" alone. A currency named with no basis stays so, and a year
    before "prices" stays a bare year when `new` is constant. Other words stand, another basis and a
    year alone among them.
    """
    names = {currency.code: currency.name for currency in offer.currencies}
    old_name = names.get(old.currency)
    new_name = names.get(new.currency, new.currency)
    words = unit_words(new, offer)
    new_basis = words[: len(words) - len(new_name) - 1].lower()
    pattern = unit_pattern(old, offer)

    def swap(match: re.Match[str]) -> str:
        said = match.group(0)
        if match.groupdict().get("alone") is not None:
            phrase = new_basis
        elif match.group("prices") is not None:
            bare_year = match.group("prices")[:1].isdigit() and new.base_year is not None
            phrase = f"{new.base_year if bare_year else new_basis} prices"
        elif match.group("basis") is not None:
            currency = new.currency if match.group("code") is not None else new_name
            phrase = f"{new_basis} {currency}"
        elif match.group("code") is not None:
            return new.currency
        else:
            # A name opens on a capital only where it opens the title, or where the title
            # capitalises a name written lower-case.
            assert old_name is not None
            if match.start() == 0 or (said[:1].isupper() and old_name[:1].islower()):
                return new_name[:1].upper() + new_name[1:]
            return new_name
        opener = phrase[:1].upper() if said[:1].isupper() else phrase[:1]
        return opener + phrase[1:]

    return re.sub(pattern, swap, title, flags=re.IGNORECASE)
