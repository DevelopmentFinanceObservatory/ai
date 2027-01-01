"""The unit, years and places changes a card offers, and the definition a change keeps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.apis.identity_view import identity_window

from harness.cards.units.card import (
    CARD_UNIT_KEY,
    FACET_KEYS,
    SummedFrame,
    UnitCard,
    block_places,
    bound_facets,
    converted_unit,
    definition_role,
    drawn_places,
    drawn_unit,
    role_column,
    stored_block,
    year,
)
from harness.cards.units.offer import offered_unit_refusal, served_unit, unit_offer
from harness.plan.search.answer import pin_block_held_back
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.plan.search.part_reads import served_places, served_span, years_with_data
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesOffer,
    RoleLabel,
    UnitChange,
    WindowOffer,
)


def card_unit_change(
    card: UnitCard,
    block: Mapping[str, Any] | None,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitChange | None:
    """The units the card's block converts into, `None` when its served unit lies outside them. A
    card on a sum has none, since a unit change would redraw it on the retrieval.
    """
    if block is None or card.total is not None:
        return None
    # A copy's places can have other currencies than its spec's.
    spec_id = block.get("spec_id")
    if (
        card.dataset_id is not None
        and isinstance(spec_id, str)
        and (drawn := currencies.get(card.dataset_id)) is not None
    ):
        currencies = {**currencies, spec_id: drawn}
    offer = unit_offer([block], currencies=currencies)
    served = served_unit(block)
    if offer is None or served is None or offered_unit_refusal(offer, served) is not None:
        return None
    return UnitChange(spec_id=card.spec_id, offer=offer.model_copy(update={"start": served}))


def stored_unit_change(
    entry: Mapping[str, Any],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitChange | None:
    """`None` when the card has no `UnitCard` or its spec's block is gone."""
    card = UnitCard.from_json(entry.get(CARD_UNIT_KEY))
    if card is None:
        return None
    block = stored_block(turn_specs, turns, card.spec_id)
    return card_unit_change(card, block, currencies=currencies)


def card_changes(
    card: UnitCard,
    block: Mapping[str, Any] | None,
    *,
    fact_summary: Mapping[str, Any] | None,
    places: bool = False,
) -> CardChanges | None:
    """The years and places a card offers to change, or `None`.

    A card whose copy binds other places than the block offers only the years Search stated for
    them. A card cut to its largest members offers neither, since other years or places have other
    members. Nor does one with no encoding, whose change could not be checked, or a sum that leaves
    someone out with no words for it.
    """
    if block is None or card.roles is None or (card.facets_unread and card.total is None):
        return None
    if card.total is not None and card.total.left_out_columns and card.left_out is None:
        return None
    held = _years_of(card, block)
    window = (
        None
        if card.cut or held is None
        else _window_offer(held, fact_summary, single=card.single, drawn=card.drawn_year)
    )
    roles = _places_offers(card, block) if places and not card.cut else []
    if window is None and not roles:
        return None
    return CardChanges(spec_id=card.spec_id, window=window, places=roles or None)


def kept_card(
    card: UnitCard,
    block: Mapping[str, Any] | None,
    *,
    fact_summary: Mapping[str, Any] | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> bool:
    """Whether a written card's entry keeps `card`. A cut card is kept so that a later revise knows
    to offer nothing. Places count as on, so a card written while they are down offers them once
    they answer again.
    """
    return (
        card.cut
        or card_unit_change(card, block, currencies=currencies) is not None
        or card_changes(card, block, fact_summary=fact_summary, places=True) is not None
    )


def years_held(block: Mapping[str, Any]) -> tuple[int, int, list[int]] | None:
    """The first and last year the block's spec has data for, and the years between with none.

    Only the coverage span reaches partly reported and projected years, so the two spans are joined.
    Years of a run the part serves are not missing, though its list has no complete data for them.
    Years between two spans that do not touch are missing.
    """
    held, span = years_with_data(block), served_span(block)
    if held is None:
        return (*span, []) if span is not None else None
    first, last, gaps = held
    if span is None:
        return held
    apart = {*range(last + 1, span[0]), *range(span[1] + 1, first)}
    served = {
        served_year
        for run in pin_block_held_back(block)
        if run.served
        for served_year in range(run.start_year, run.end_year + 1)
    }
    return min(first, span[0]), max(last, span[1]), sorted((apart | set(gaps)) - served)


def scope_needs_years(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]] | None:
    """The places the card's copy binds when they are not the block's, so that Search must be read
    for their years. Roles compare by noun, so one keyed by its axis and by its noun are the
    same.
    """
    scoped = card.places
    if scoped is None or _by_noun(scoped) == _by_noun(block_places(block)):
        return None
    return scoped


def _by_noun(places: Mapping[str, list[str]]) -> dict[str, list[str]]:
    return {definition_role(role): sorted(refs) for role, refs in places.items()}


def _years_of(card: UnitCard, block: Mapping[str, Any]) -> tuple[int, int, list[int]] | None:
    """The years the card's spec has over the places it shows: the block's, or those Search stated."""
    scoped = scope_needs_years(card, block)
    if scoped is None:
        return years_held(block)
    years = card.years
    if (
        years is None
        or years.spec_id != card.spec_id
        or {r: sorted(v) for r, v in years.entities.items()}
        != {r: sorted(v) for r, v in scoped.items()}
    ):
        return None
    return years.first, years.last, list(years.gaps)


def window_include(definition: Mapping[str, Any] | None) -> dict[str, Any]:
    include = (identity_window(definition or {}) or {}).get("include")
    return {"include": list(include)} if isinstance(include, list) and include else {}


def drawn_window(card: UnitCard, definition: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The window that pins the one year a card showing one value per series draws, whatever its
    data has, so the picker lists the places with a value that year. `None` for any other card.
    """
    if not card.single or card.drawn_year is None:
        return None
    year = card.drawn_year
    return {"kind": "range", "from": year, "to": year, **window_include(definition)}


def facets_held(card: UnitCard, definition: Mapping[str, Any] | None) -> bool:
    """Whether a fetch binds every facet the card was drawn with, so that one over more years elects
    no other. The conversion that serves a converted unit keeps it, so it counts as bound.
    """
    drawn = {
        FACET_KEYS.get(axis, axis)
        for axis, ref in (card.facets or {}).items()
        if not (axis == "unit" and converted_unit(ref) is not None)
    }
    return drawn <= set(bound_facets(card, definition) or {})


def drawn_set(
    card: UnitCard,
    definition: Mapping[str, Any] | None,
    facets: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The route 5 `set` that pins what the card shows and its `definition` leaves unstated: the one
    drawn year, each facet of `facets`, and the converted unit.
    """
    pinned: dict[str, Any] = {}
    window = drawn_window(card, definition)
    if window is not None:
        pinned["window"] = window
    unit = drawn_unit(card, definition)
    if unit is not None:
        pinned["unit"] = unit
    stated = (definition or {}).get("facets") or {}
    unstated = {axis: node for axis, node in (facets or {}).items() if stated.get(axis) != node}
    if unstated:
        pinned["facets"] = unstated
    return pinned


def _latest_end(end: Any) -> int | None:
    if not isinstance(end, Mapping) or end.get("anchor") != "latest":
        return None
    offset = end.get("offset", 0)
    return offset if isinstance(offset, int) and not isinstance(offset, bool) else None


def kept_window(stored: Mapping[str, Any], year: int) -> dict[str, Any] | None:
    """The window a key number with a change names when its year moves, so that its change keeps the
    start it compares from. `None` for a start at or after `year`: the change then compares the
    year before.
    """
    change = stored.get("change")
    if stored.get("type") != "stat_card" or not isinstance(change, Mapping):
        return None
    window = stored.get("window")
    window = window if isinstance(window, Mapping) else {}
    start, end = window.get("start"), window.get("end")
    first = _latest_end(start)
    if first is not None and first < 0 and _latest_end(end) == 0:
        return {"start": start, "end": end}
    basis = change.get("basis")
    ends = basis if isinstance(basis, list) and len(basis) == 2 else [start, end]
    labels = [str(e) for e in ends if isinstance(e, str | int) and not isinstance(e, bool)]
    if len(labels) != 2 or not all(len(label) == 4 and label.isdigit() for label in labels):
        return None
    first_year, last_year = (int(label) for label in labels)
    if first_year >= last_year - 1 or first_year >= year:
        return None
    return {"start": labels[0], "end": str(year)}


def basis_window(
    window: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    years_moved: bool,
    first_year: int | None,
) -> dict[str, Any]:
    """`window` with its start lowered so that the frame has the periods the stored change compares.

    An end counted from the latest counts back from the year drawn, and no further than
    `first_year`. The start is only ever lowered.
    """
    start, end = window.get("start_year"), window.get("end_year")
    change = stored.get("change")
    if not (isinstance(start, int) and isinstance(end, int) and isinstance(change, Mapping)):
        return dict(window)
    basis = change.get("basis")
    basis = basis if isinstance(basis, list) else []
    stated = stored.get("window")
    stated = stated if isinstance(stated, Mapping) else {}
    if years_moved:
        kept = kept_window(stored, end) or {}
        periods = [*kept.values(), *(e for e in basis if isinstance(e, Mapping)), str(end - 1)]
    else:
        periods = [*basis, stated.get("start"), stated.get("end")]
        if all(period is None for period in periods):
            periods = [str(end - 1)]
    years = [_period_year(period, end=end, first_year=first_year) for period in periods]
    return {**window, "start_year": min([start, *(y for y in years if y is not None)])}


# How far back an end counted from the latest is fetched when the data states no first year. It
# stops a malformed offset.
_OFFSET_FLOOR = 50


def _period_year(period: Any, *, end: int, first_year: int | None) -> int | None:
    offset = _latest_end(period)
    if offset is None:
        return year(period)
    if first_year is None:
        return max(end + offset, end - _OFFSET_FLOOR)
    return max(end + offset, min(first_year, end))


def _window_offer(
    held: tuple[int, int, list[int]],
    fact_summary: Mapping[str, Any] | None,
    *,
    single: bool,
    drawn: int | None = None,
) -> WindowOffer | None:
    """The years a card can change to. A `single` card offers the year it draws as both bounds, and
    nothing when that year is unknown.
    """
    if single:
        start = end = drawn
    else:
        window = (fact_summary or {}).get("window") or {}
        start, end = year(window.get("start")), year(window.get("end"))
    if start is None or end is None or end < start:
        return None
    first, last, gaps = min(held[0], start), max(held[1], end), held[2]
    if first == last:
        return None
    missing = [year for year in gaps if first < year < last]
    return WindowOffer(
        start_year=start,
        end_year=end,
        first_year=first,
        last_year=last,
        missing_years=missing or None,
        single=True if single else None,
    )


def _places_offers(card: UnitCard, block: Mapping[str, Any]) -> list[PlacesOffer]:
    """One offer per role of the card's encoding, whatever number of places it shows."""
    labels = {**place_labels(block), **(card.labels or {})}
    shown = drawn_places(card, block)
    roles = dict(card.roles or {})
    # In the order Search lists the block's places, so every redraw lists the roles alike.
    listed = [entity.role for entity in served_places(block)]
    roles = dict(
        sorted(
            roles.items(), key=lambda kv: listed.index(kv[0]) if kv[0] in listed else len(listed)
        )
    )
    most = dict(card.most or {})
    if card.total is not None:
        roles, most = _summed_roles(card.total, roles, shown, most)
    # A place with no name is not shown by its ref, so its role offers no change.
    return [
        PlacesOffer(
            role=role,
            multiple=several,
            chosen=[PlaceOption(id=ref, label=labels[ref]) for ref in shown[role]],
            max=most.get(role),
            label=RoleLabel(**forms) if (forms := (card.nouns or {}).get(role)) else None,
        )
        for role, several in roles.items()
        if shown.get(role)
        and all(labels.get(ref) for ref in shown[role])
        and (most.get(role) is None or len(shown[role]) <= most[role])
    ]


def _summed_roles(
    total: SummedFrame,
    roles: Mapping[str, bool],
    shown: Mapping[str, list[str]],
    most: Mapping[str, int],
) -> tuple[dict[str, bool], dict[str, int]]:
    """The roles a card on a sum offers places for. One the sum adds up offers them only while it
    shows one place, one at a time. One the sum leaves a member out of offers none, since the
    place picked could be that member.
    """
    kept: dict[str, bool] = {}
    limits = dict(most)
    for role, several in roles.items():
        if role_column(role) in total.left_out_columns:
            continue
        if role_column(role) in total.group_by:
            kept[role] = several
        elif len(shown.get(role) or ()) == 1:
            kept[role] = False
            limits[role] = 1
    return kept, limits


def place_labels(block: Mapping[str, Any]) -> dict[str, str]:
    return {entity.ref: entity.label or entity.ref for entity in served_places(block)}


def stored_card_changes(
    entry: Mapping[str, Any],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    *,
    places: bool = False,
) -> CardChanges | None:
    """`card_changes` of a stored card, `None` when it has no `UnitCard` or its spec's block is
    gone.
    """
    card = UnitCard.from_json(entry.get(CARD_UNIT_KEY))
    if card is None:
        return None
    return card_changes(
        card,
        stored_block(turn_specs, turns, card.spec_id),
        fact_summary=entry.get("fact_summary"),
        places=places,
    )
