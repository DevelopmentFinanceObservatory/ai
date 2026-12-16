"""The change builders of a unit card: the unit, window and places changes a card offers, and the identity a change keeps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.apis.identity_view import engine_view, identity_window, is_version_2, with_window
from data_mcp.definitions.writes import EditNeedsServer

from harness.cards.units.card import (
    CARD_UNIT_KEY,
    SummedFrame,
    UnitCard,
    bound_facets,
    chosen_places,
    drawn_places,
    open_roles_left_open,
    role_column,
    stored_block,
    year,
)
from harness.cards.units.offer import offered_unit_refusal, served_unit, unit_offer
from harness.cards.units.place_options import peers_listable
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesOffer,
    RoleLabel,
    UnitChange,
    WindowOffer,
)


def card_unit_change(card: UnitCard, block: Mapping[str, Any] | None) -> UnitChange | None:
    """The `unit_change` of a card reading `card`'s spec, whose Search block is
    `block`: the units the block converts into, starting on the one it is
    served in; `None` when it converts into none or its served unit lies
    outside them, and for a card on a sum (`UnitCard.total`), whose unit
    change would redraw the card on the retrieval and not on its sum."""
    if block is None or card.total is not None:
        return None
    offer = unit_offer([block])
    served = served_unit(block)
    if offer is None or served is None or offered_unit_refusal(offer, served) is not None:
        return None
    return UnitChange(spec_id=card.spec_id, offer=offer.model_copy(update={"start": served}))


def stored_unit_change(
    entry: Mapping[str, Any], turn_specs: Mapping[str, Any], turns: list[dict[str, Any]]
) -> UnitChange | None:
    """The `unit_change` of the card whose stored entry is `entry`: its
    `UnitCard` with the Search block a turn kept for its spec, read as
    `unit_move` reads them. `None` for a card stored with no `UnitCard`, or
    whose spec's block is gone or converts into none."""
    card = UnitCard.from_json(entry.get(CARD_UNIT_KEY))
    if card is None:
        return None
    return card_unit_change(card, stored_block(turn_specs, turns, card.spec_id))


def card_changes(
    card: UnitCard,
    block: Mapping[str, Any] | None,
    *,
    fact_summary: Mapping[str, Any] | None,
    places: bool = False,
) -> CardChanges | None:
    """The `card_changes` of a card reading `card`'s spec, whose Search block
    is `block`, that draws the years its `fact_summary` states; `None` when it
    offers no change.

    `window` is offered when the card draws one year or a range and its data
    holds more than one: Search's `years_with_data`, else the window its
    answer serves (`download.window`, then `coverage.window`), widened to the
    years the card draws. A card whose scope names other places than the
    block offers the years Search stated for them (`UnitCard.years`), and
    none while it states none for its spec and places. With `places`
    (Search's places door is on), `places` holds each role whose places the
    card draws. A card cut to its largest members at one period
    (`UnitCard.cut`) offers neither, since other years or places have other
    largest members, and nor does a card stored with no encoding
    (`UnitCard.roles` is `None`), since a change of its years or places
    cannot be checked against what it draws. A card whose spec is a version 2
    identity offers no places, since its identity over other places is an edit
    only Search makes (`places_identity`)."""
    if block is None or card.roles is None or (card.facets_unread and card.total is None):
        return None
    held = _years_of(card, block)
    window = (
        None
        if card.cut or held is None
        else _window_offer(held, fact_summary, single=card.single, drawn=card.drawn_year)
    )
    over_places = places and not card.cut and not _version_2(block)
    roles = _places_offers(card, block) if over_places else []
    if window is None and not roles:
        return None
    return CardChanges(spec_id=card.spec_id, window=window, places=roles or None)


def kept_card(
    card: UnitCard, block: Mapping[str, Any] | None, *, fact_summary: Mapping[str, Any] | None
) -> bool:
    """Whether a written card's entry keeps `card`: when the card converts
    its unit, offers years or places with Search's places door on, or is cut
    to its largest members (`UnitCard.cut`), which a later revise or swap
    reads back so the card offers no years or places. The door's state
    applies when an offer is served, so a card written while Places is down
    keeps what it offers once Places answers again."""
    return (
        card.cut
        or card_unit_change(card, block) is not None
        or card_changes(card, block, fact_summary=fact_summary, places=True) is not None
    )


def years_held(block: Mapping[str, Any]) -> tuple[int, int, list[int]] | None:
    """The first and last year `block`'s spec holds data, with the years
    between them it holds none of. They come from `years_with_data` where
    Search states it, else from the window its answer serves, with none
    missing."""
    resolved = block.get("resolved") or {}
    held = resolved.get("years_with_data")
    if isinstance(held, Mapping):
        start, end = held.get("start_year"), held.get("end_year")
        if isinstance(start, int) and isinstance(end, int):
            gaps = [year for year in held.get("gap_years") or () if isinstance(year, int)]
            return start, end, gaps
    for window in (
        (resolved.get("download") or {}).get("window"),
        (resolved.get("coverage") or {}).get("window"),
    ):
        if isinstance(window, Mapping):
            start, end = window.get("start_year"), window.get("end_year")
            if isinstance(start, int) and isinstance(end, int):
                return start, end, []
    return None


def _scoped_entities(card: UnitCard) -> dict[str, list[str]] | None:
    """The places `card`'s scope names, by role, refs without the `dcid:`
    mark; `None` when it names none."""
    scoped = (card.scope or {}).get("entities")
    if not isinstance(scoped, Mapping):
        return None
    return {
        str(role): [str(ref).removeprefix("dcid:") for ref in refs]
        for role, refs in scoped.items()
        if isinstance(refs, list)
    }


def scope_needs_years(card: UnitCard, block: Mapping[str, Any]) -> dict[str, list[str]] | None:
    """The places `card`'s scope names when they are not `block`'s own, so
    the block's years do not describe the card and Search must be read for
    them (`UnitCard.years`); `None` when the block's years do."""
    scoped = _scoped_entities(card)
    identity = (block.get("definition") or {}).get("identity") or {}
    own = {
        str(role): [str(ref) for ref in refs]
        for role, refs in (engine_view(identity).get("entities") or {}).items()
        if isinstance(refs, list)
    }
    if scoped is None or {r: sorted(v) for r, v in scoped.items()} == {
        r: sorted(v) for r, v in own.items()
    }:
        return None
    return scoped


def _years_of(card: UnitCard, block: Mapping[str, Any]) -> tuple[int, int, list[int]] | None:
    """The years `card`'s spec holds over the places it shows: the block's
    (`years_held`), else, for a scope naming other places, the ones Search
    stated for those places and that spec (`UnitCard.years`)."""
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


def window_include(card: UnitCard, block: Mapping[str, Any]) -> dict[str, Any]:
    """The `include` of the window `card` reads, as `{"include": [...]}`, or
    `{}` for none. The window is its scope's, which replaces the block's
    whole, else the one its block's identity requests."""
    window = (card.scope or {}).get("window")
    if not isinstance(window, Mapping):
        window = identity_window((block.get("definition") or {}).get("identity") or {})
    include = window.get("include") if isinstance(window, Mapping) else None
    return {"include": list(include)} if isinstance(include, list) and include else {}


def drawn_window(card: UnitCard, block: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `get_data` window `card` reads over its block, with the `include`
    of the window it reads (`window_include`). A card showing one value per
    series reads the one year it draws (`drawn_year`), whatever its data
    holds and its scope or block requests, so the picker lists the places
    with a value that year and a change of its places fetches it, which its
    title keeps. Any other card reads its scope's window; `None` when the
    scope names none, so the block's own applies."""
    if card.single and card.drawn_year is not None:
        year = card.drawn_year
        return {
            "kind": "range",
            "start_year": year,
            "end_year": year,
            **window_include(card, block),
        }
    window = (card.scope or {}).get("window")
    return dict(window) if isinstance(window, Mapping) else None


def facets_held(card: UnitCard, block: Mapping[str, Any] | None) -> bool:
    """Whether a change's fetch of `card` binds every facet the card was drawn
    with (`bound_facets`), so a fetch over more years than the card draws
    elects none the card does not show. A card whose spec's identity binds a
    facet otherwise, as a unit request does, and a `continued` card, whose
    method stays unbound, do not, and `strayed_facets` would refuse a redraw
    the wider fetch elected another facet for."""
    return set(card.facets or {}) <= set(bound_facets(card, block) or {})


def _latest_end(end: Any) -> int | None:
    """The offset of a window or basis end counted from the latest, `None` for
    any other end."""
    if not isinstance(end, Mapping) or end.get("anchor") != "latest":
        return None
    offset = end.get("offset", 0)
    return offset if isinstance(offset, int) and not isinstance(offset, bool) else None


def kept_window(stored: Mapping[str, Any], year: int) -> dict[str, Any] | None:
    """The window a key number stored as `stored`, with a change, names when a
    change of years moves it to `year`, so its change keeps the start it
    compares from: a window counted from the latest and ending there, as
    stored, since the fetch ends at `year`; else, for a basis of years that
    spans more than one (`["2015", "2022"]`), its first year to `year`, which
    "since 2015" moved to 2020 reads. `None` for any other card, and for a
    start at or after `year`: its change then compares the year before, as a
    new key number's does."""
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
    """`window`, the `get_data` window a change of a yearly key number's years or
    places fetches, ending at the year it draws, its start lowered so the frame
    holds the periods the change stored as `stored` compares: on a change of
    places (`years_moved` false) each period the stored card states, its basis's
    ends and its window's, else the year before; on a change of years the start
    its window keeps (`kept_window`), else the year before, and each basis end
    counted from the latest, which the change keeps. An end counted from the
    latest counts years back from the year drawn, and is fetched no further back
    than `first_year`, the first year the card's data holds, or with no such year
    than `_OFFSET_FLOOR` years back. The start is only ever lowered, and a window
    with no years, or a card with no change, is returned as given."""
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


# How many years back `basis_window` fetches an end counted from the latest when
# the card's data states no first year. A stored offset was resolved against the
# series' own periods, so it is bounded by the series' length; the floor stops a
# malformed one.
_OFFSET_FLOOR = 50


def _period_year(period: Any, *, end: int, first_year: int | None) -> int | None:
    """The year `basis_window` fetches from for `period`: a label's own year, and
    for an end counted from the latest `end` plus its offset, no earlier than
    `first_year`, or than `_OFFSET_FLOOR` years before `end` when `first_year` is
    `None`."""
    offset = _latest_end(period)
    if offset is None:
        return year(period)
    if first_year is None:
        return max(end + offset, end - _OFFSET_FLOOR)
    return max(end + offset, min(first_year, end))


def effective_identity(card: UnitCard, block: Mapping[str, Any]) -> dict[str, Any]:
    """The identity `card` reads, which the picker's search, the years read
    for new places (`years_identity`) and a change's fetch all state: its
    block's, with the places its scope names (each of the block's
    `open_roles` on an axis they bind closed, as the data API closes it),
    the window it draws (`drawn_window`), and the facets a change's fetch
    binds (`bound_facets`), each bound by value, in place of the block's
    own, as the data API reads `get_data`'s scope over it.

    Raises:
        EditNeedsServer: If the block's identity is a version 2 one and the card
            scopes other places or binds facets, an edit only Search makes.
    """
    own = (block.get("definition") or {}).get("identity") or {}
    identity = dict(own)
    scoped = _scoped_entities(card)
    facets = bound_facets(card, block)
    if is_version_2(own) and (scoped is not None or facets is not None):
        raise EditNeedsServer
    if scoped is not None:
        identity["entities"] = scoped
        identity.pop("open_roles", None)
        if left := open_roles_left_open(own, scoped):
            identity["open_roles"] = left
    window = drawn_window(card, block)
    if window is not None:
        identity = with_window(identity, window)
    if facets is not None:
        identity["facets"] = {
            axis: {"state": "value", "ref": binding["ref"]} for axis, binding in facets.items()
        }
    return identity


def _version_2(block: Mapping[str, Any]) -> bool:
    return is_version_2((block.get("definition") or {}).get("identity") or {})


def places_identity(card: UnitCard, block: Mapping[str, Any]) -> dict[str, Any]:
    """The identity a read of the places `card` can change to states
    (`effective_identity`), for a card whose places can change.

    Raises:
        EditNeedsServer: If the block's identity is a version 2 one, whose
            identity over other places only Search makes.
    """
    if _version_2(block):
        raise EditNeedsServer
    return effective_identity(card, block)


def years_identity(card: UnitCard, block: Mapping[str, Any]) -> dict[str, Any]:
    """The identity whose years Search states for the places `card`'s scope
    names (`harness.cards.units.switch.scope_years`): `effective_identity`, over the
    years its block requests with the `include` the card reads, since the
    card offers every year its spec holds over those places, and not only
    the ones it draws.

    Raises:
        EditNeedsServer: As `effective_identity` does.
    """
    identity = effective_identity(card, block)
    own = identity_window((block.get("definition") or {}).get("identity") or {})
    if own is None:
        return with_window(identity, None)
    window = {k: v for k, v in own.items() if k != "include"}
    return with_window(identity, {**window, **window_include(card, block)})


def _window_offer(
    held: tuple[int, int, list[int]],
    fact_summary: Mapping[str, Any] | None,
    *,
    single: bool,
    drawn: int | None = None,
) -> WindowOffer | None:
    """The years a card can change to. A card showing one value per series
    (`single`) offers the year it draws (`drawn`) as both bounds, and no
    window when that year is unknown; any other card offers the years its
    `fact_summary` states it draws."""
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
    """One offer per role of the card's encoding (`UnitCard.roles`), taking
    several places where it says so, whatever number it shows now. A role
    showing a place neither the block nor the card's labels name offers
    none."""
    labels = {**place_labels(block), **(card.labels or {})}
    shown = drawn_places(card, block)
    roles = dict(card.roles or {})
    # In the order Search lists the block's places, so every redraw lists
    # the roles alike.
    listed = [
        str(entity.get("role"))
        for entity in (block.get("resolved") or {}).get("entities") or ()
        if isinstance(entity, Mapping)
    ]
    roles = dict(
        sorted(
            roles.items(), key=lambda kv: listed.index(kv[0]) if kv[0] in listed else len(listed)
        )
    )
    most = dict(card.most or {})
    if card.total is not None:
        roles, most = _summed_roles(card.total, roles, shown, most)
    # A place with no name is not shown by its ref, so its role offers no
    # change, and nor does a role drawing more places than it can take.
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
        and peers_listable(role, chosen_places(card, block).get(role) or (), block)
    ]


def _summed_roles(
    total: SummedFrame,
    roles: Mapping[str, bool],
    shown: Mapping[str, list[str]],
    most: Mapping[str, int],
) -> tuple[dict[str, bool], dict[str, int]]:
    """The roles a card on the sum `total` offers places for, each with
    whether it takes several, and the most places each can draw: a role
    whose column the sum keeps as `roles` and `most` have it, and a role
    whose column the sum adds up only while the card shows one place for it,
    one place at a time, so the sum still runs over one place."""
    kept: dict[str, bool] = {}
    limits = dict(most)
    for role, several in roles.items():
        if role_column(role) in total.group_by:
            kept[role] = several
        elif len(shown.get(role) or ()) == 1:
            kept[role] = False
            limits[role] = 1
    return kept, limits


def place_labels(block: Mapping[str, Any]) -> dict[str, str]:
    """The label Search gives each place `block` binds, by ref."""
    return {
        str(entity["ref"]): str(entity.get("label") or entity["ref"])
        for entity in (block.get("resolved") or {}).get("entities") or ()
        if isinstance(entity, Mapping) and entity.get("ref")
    }


def stored_card_changes(
    entry: Mapping[str, Any],
    turn_specs: Mapping[str, Any],
    turns: list[dict[str, Any]],
    *,
    places: bool = False,
) -> CardChanges | None:
    """The `card_changes` of the card whose stored entry is `entry`, read as
    `change_move` reads them. `None` for a card stored with no `UnitCard`,
    or whose spec's block is gone or offers no change."""
    card = UnitCard.from_json(entry.get(CARD_UNIT_KEY))
    if card is None:
        return None
    return card_changes(
        card,
        stored_block(turn_specs, turns, card.spec_id),
        fact_summary=entry.get("fact_summary"),
        places=places,
    )
