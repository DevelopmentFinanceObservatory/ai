"""The move builders of a unit card: the unit and change moves an edit applies, their refusal notes, and the retitling of a card for a new unit."""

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
    """A unit change the route admitted: the card (`component_id`, titled
    `title`), what it reads (`card`), the unit it is served in (`served`) and
    the one it moves to (`unit`), within `offer`, with the Search block of its
    spec and the newest reading of that spec, `None` when no reading names it."""

    component_id: str
    title: str
    card: UnitCard
    served: UnitChoice
    unit: UnitChoice
    offer: UnitOffer
    block: dict[str, Any]
    reading: SearchReading | None


# The `detail` of a unit change refused because the card moved on: the client
# shows it in the reply.
UNIT_STALE_NOTE = "This card has changed since its unit menu opened, so nothing changed."
UNIT_GONE_NOTE = "This card is no longer on the canvas, so nothing changed."
# The refusal of a unit change of a card on the canvas that offers none.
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
    """Card `component_id` as a unit change or a change of years or places
    reads it, from a conversation's canvas (`composition`), its digest
    entries (`components`) and the `turn_specs` and `turns` that keep each
    spec's Search block: what it reads, its spec's Search block, its
    digest entry and its title; or its refusal's constraint and detail:
    `scope_choice_stale` with `UNIT_GONE_NOTE` when the card is off the
    canvas and with `stale` when it reads a spec other than `spec_id` (any,
    with `None`), and `unoffered` for a card on the canvas that can change
    nothing, because it kept nothing a change reads or no turn kept its
    spec's block."""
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
    """The change `pick` asks of the conversation whose canvas
    (`composition`), digest entries (`components`), `turn_specs`, `turns` and
    `turn_readings` these are, or its refusal's constraint
    and detail: `scope_choice_stale` when the card is off the canvas or its
    `provenance.inputs[0]` names a spec other than `pick.spec_id`;
    `unit_not_offered` for a card that offers no unit change, a unit the
    card's offer does not hold or the one it already shows. The offer reads
    `currencies`, the conversation's held route 7 currencies by dataset. `pick.turn`
    plays no part."""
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
    """A change of a card's years or places the route admitted: the card
    (`component_id`, titled `title`), what it reads (`card`), the change, the
    route 5 `edit` its new retrieval reads (of the dataset the card draws, or, for a
    change of places, of the one route 7 listed them for, as route 7 wrote it), the
    places each role of the new retrieval binds, by the card's role keys (`places`,
    `None` for the block's), its words (`words`: "2010 to 2024", "Uganda"), the offer it
    was checked against (`offer`) and the Search block of its spec. A change
    of places carries the labels of the places it leaves and shows (`old` and
    `new`) and the places route 7 listed for its role (`listed`). `drawn` are
    the first and last year the card draws, as its fact summary states them,
    `None` when it states none."""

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
# The refusal of a change of years or places of a card on the canvas that
# offers none.
CHANGE_UNOFFERED = ("change_not_offered", "This card's years and places cannot change.")
# How `/places` refuses a card on the canvas that offers no change.
PLACES_UNOFFERED = ("scope_choice_stale", CHANGE_STALE_NOTE)


# The refusal of a change of places on a deployment whose apis mounts no /v2
# datasets routes (`harness.cards.units.place_options.PlacesNotServedError`), which the route
# answers as `/places` does, 503 `capability_unavailable`.
PLACES_NOT_SERVED = "places_not_served"


# The `detail` of a change refused because route 7's places could not be read.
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
    """The card `component_id` as a change reads it, from a conversation's
    canvas (`composition`), digest entries (`components`), `turn_specs` and
    `turns`: what it
    reads, its spec's Search block, its offer and its title; or its refusal's
    constraint and detail: `scope_choice_stale` when the card is off the
    canvas or reads a spec other than `spec_id` (any, with `None`), and
    `unoffered` when it offers no change (`/places` answers that
    `scope_choice_stale` too, as its contract states, and `change_move` answers
    `CHANGE_UNOFFERED`). `places` says whether places are offered."""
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
    """The change `pick` asks of the conversation `conversation_id` whose
    canvas (`composition`), digest entries (`components`), `turn_specs` and
    `turns` these are, or its refusal's constraint
    and detail: `scope_choice_stale` as `changeable` refuses;
    `change_not_offered` for a card that offers no change, years or places
    outside the card's offer, or the ones it shows; `change_no_data` for years
    its data holds none of. A change
    of places reads the places its role can change to from route 7 through
    `reader` (`None` when off), or takes them from `listed`
    when the route read them already, and is refused
    `place_options_unavailable` when they cannot be read, and
    `change_not_offered` when route 7 refuses to list them (a 400, 404 or 422).
    `definitions` looks up the `/v2` definition on record for the dataset the card
    draws (`harness.turn.conversation.state.ConversationState.held_definition`), which
    states the window `include` a change of years keeps and what the places are listed
    under (`drawn_set`)."""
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
    """Why `change` is refused before route 7 is read: a role the card does not
    offer, a count its `multiple` or `max` does not allow, or the places it
    shows."""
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
    # The edit route 7 wrote, of the dataset it listed the places for, so a card
    # showing one value per series fetches the year its title keeps. A place with
    # none there holds no figures, and a place route 7 wrote no edit for is not offered.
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
    """The newest reading whose own spec_id is `spec_id`, the open turn's first."""
    newest_first = [
        *reversed(turn_readings),
        *(r for turn in reversed(turns) for r in reversed(turn.get("readings") or ())),
    ]
    for stored in newest_first:
        if isinstance(stored, Mapping) and stored.get("spec_id") == spec_id:
            return SearchReading.model_validate(stored)
    return None


def unit_pattern(unit: UnitChoice, offer: UnitOffer | None) -> str:
    """The pattern, read case-insensitively, of each phrase that names `unit`
    (`retitled` lists them): the currency by its code or by the name `offer`
    gives it (by its code alone with no offer), after an optional price
    basis; a price basis followed by "prices"; or, for a constant unit,
    "constant <base year>" alone."""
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

    A phrase is the currency `old` is served in, by its code or by the name
    `offer` gives it, after an optional price basis; a price basis followed by
    "prices"; or, when `old` is constant, "constant <base year>" alone. The
    basis is the one `old` is served in: "constant" or "constant <base
    year>" when `old` is constant, "current" when it is current, and "<base
    year>" before "prices" when it is constant. The whole phrase is written
    again from `new`, its basis in the words `unit_words` gives it
    ("constant 2023", "current"): the basis and the new currency, by code or
    by name as the phrase named the old one, the basis and "prices", or the
    basis alone. A currency named with no basis is named alone, and a year
    before "prices" stays a bare year when `new` is constant. Any other words
    stand, another basis and a year alone among them.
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
            # A name opens on a capital only where it opens the title, or
            # where the title capitalises a name written lower-case.
            assert old_name is not None
            if match.start() == 0 or (said[:1].isupper() and old_name[:1].islower()):
                return new_name[:1].upper() + new_name[1:]
            return new_name
        opener = phrase[:1].upper() if said[:1].isupper() else phrase[:1]
        return opener + phrase[1:]

    return re.sub(pattern, swap, title, flags=re.IGNORECASE)
