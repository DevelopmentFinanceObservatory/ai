"""The titles and meta lines a changed card is redrawn with."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from common.reading.lists import joined

from harness.cards.units.card import UnitCard, drawn_places
from harness.cards.units.changes import card_unit_change, place_labels
from harness.cards.units.moves import ChangeMove, unit_pattern
from harness.cards.units.offer import served_unit
from harness.wire.units import WindowChange

# The period `harness.tools.charts._card_title` ends a title on: ", 2015 to 2023",
# ", 2023", ", 2015/16", ", latest year", ", last 5 years", and the dashed
# range a model writes, ", 1960-2024" or with an en dash.
_PERIOD_TAIL = re.compile(
    r",\s+(?:\d{4}(?:/\d{2,4})?(?:(?:\s+to\s+|\s*[-\u2013]\s*)\d{4}(?:/\d{2,4})?)?"
    r"|latest \w+|last \d+ \w+)$"
)
_ANY_YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")
# The longest title `harness.tools.charts._card_title` writes.
_TITLE_CHARS = 120


def period_words(start: int, end: int) -> str:
    """A period as a card title states it: "2023", "2010 to 2024"."""
    return str(start) if start == end else f"{start} to {end}"


def unit_said(move: ChangeMove) -> str | None:
    """The pattern of the phrases that name the unit the card is served in
    (`harness.cards.units.moves.unit_pattern`), so the year in "constant 2023 US
    dollars" reads as no period. It names the unit by the offer's words where
    the unit can change, else by the served unit's (`served_unit`) with its
    currency by code. `None` where the block states no unit."""
    change = card_unit_change(move.card, move.block)
    if change is not None:
        return unit_pattern(change.offer.start, change.offer)
    served = served_unit(move.block)
    return unit_pattern(served, None) if served is not None else None


def _names_a_year(text: str, unit: str | None) -> bool:
    """Whether `text` names a four-digit year outside the unit's own words."""
    if unit is not None:
        text = re.sub(unit, " ", text, flags=re.IGNORECASE)
    return _ANY_YEAR.search(text) is not None


def _title_subject(title: str, unit: str | None = None) -> str | None:
    """`title` without the period `make_charts` ended it on, or the whole title
    when it ends on none. `None` when what is left still names a year outside
    the unit's words (`unit`, `unit_said`), such as a cut's suffix or a
    period the title words in its own way."""
    subject = _PERIOD_TAIL.sub("", title, count=1)
    return None if _names_a_year(subject, unit) else subject


def _cut_words(text: str, room: int) -> str:
    """`text` cut at a word boundary to at most `room` characters."""
    if len(text) <= room:
        return text
    cut = text[: max(room, 0) + 1].rsplit(" ", 1)[0].rstrip(" ,")
    return cut if len(cut) <= room else text[: max(room, 0)]


def changed_title(title: Any, move: ChangeMove) -> str:
    """The title of the card `move` redraws (`_changed_title`), with who the card's sum
    leaves out (`UnitCard.left_out`) stated before its period, whole."""
    text = title if isinstance(title, str) else ""
    if move.card.left_out is None:
        return _changed_title(text, move, room=_TITLE_CHARS)
    clause = f", {move.card.left_out}"
    changed = _changed_title(text.replace(clause, "", 1), move, room=_TITLE_CHARS - len(clause))
    tail = _PERIOD_TAIL.search(changed)
    at = len(changed) if tail is None else tail.start()
    return f"{changed[:at]}{clause}{changed[at:]}"


def _changed_title(text: str, move: ChangeMove, *, room: int) -> str:
    """`text`, the title of the card `move` redraws, in at most `room` characters and
    naming no year or place the card no longer shows.

    A change of years keeps the subject the title opened on
    (`_title_subject`) and states the new period after it, whole. A change
    of places renames the places in the title where it can
    (`_renamed_places`), else builds the title from the Search block's
    facts (`_composed_title`) with the period the title ended on, or the
    card's years where it ended on none (its offer's, else the ones it draws). A title whose subject cannot be
    read, or a card with no title, is built from the block's facts too.

    A card on a sum (`harness.cards.units.card.UnitCard.total`) whose title counts
    the members it adds up (`_counts_members`, "from 32 donors") is built
    from the block's facts, with the new period or the one its title ended
    on, since other years or places can add up another number."""
    card = replace(move.card, scope=move.scope)
    summed = move.card.total is not None and _counts_members(text, move)
    if isinstance(move.change, WindowChange):
        period = period_words(move.change.start_year, move.change.end_year)
        subject = _title_subject(text, unit_said(move)) if text and not summed else None
        if subject:
            return f"{_cut_words(subject, room - len(period) - 2)}, {period}"
        return _composed_title(move.block, card, period, most=room)
    renamed = None if summed else _renamed_places(text, move, room=room)
    if renamed is not None:
        return renamed
    tail = _PERIOD_TAIL.search(text)
    window = move.offer.window
    if tail is not None:
        period = tail.group(0).removeprefix(",").strip()
    elif window is not None:
        period = period_words(window.start_year, window.end_year)
    elif move.drawn is not None:
        period = period_words(*move.drawn)
    else:
        period = None
    return _composed_title(move.block, card, period, most=room)


def _counts_members(title: str, move: ChangeMove) -> bool:
    """Whether `title`, before the period it ends on and outside the unit's
    words (`unit_said`, so "constant 2023 US dollars" counts nothing), holds
    a number other than a year the card's offer spans: a count ("32 donors",
    "8 largest of 36") that another sum may not share."""
    subject = _PERIOD_TAIL.sub("", title)
    if (unit := unit_said(move)) is not None:
        subject = re.sub(unit, " ", subject, flags=re.IGNORECASE)
    window = move.offer.window
    years = range(window.first_year, window.last_year + 1) if window is not None else range(0)
    return any(int(number) not in years for number in re.findall(r"\b\d+\b", subject))


def _named(label: str) -> str:
    """The pattern of `label` as a whole word or phrase."""
    return rf"(?<!\w){re.escape(label)}(?!\w)"


def _renamed_places(title: str, move: ChangeMove, *, room: int) -> str | None:
    """`title` naming the places the role shows where it named the ones it
    showed (`move.old`, `move.new`): their words as a reader lists them
    (`joined`) replaced whole; else, for a change swapping places one
    for one, each place it left named once in the title replaced by the one
    that took its place. `None` when neither holds, when the title already
    names a place the change brings, or when a place the card left is still
    named after it."""
    old, new = list(move.old), list(move.new)
    if not title or not old:
        return None
    left = [label for label in old if label not in new]
    arrived = [label for label in new if label not in old]
    if any(re.search(_named(label), title) for label in arrived):
        # "Aid to Kenya compared with Uganda" would read "Uganda compared
        # with Uganda".
        return None
    listed = joined(old, oxford=False)
    renamed: str | None = None
    if re.search(_named(listed), title):
        renamed = re.sub(_named(listed), lambda _: joined(new, oxford=False), title, count=1)
    elif (
        len(old) == len(new)
        and len(left) == len(arrived)
        and all(len(re.findall(_named(label), title)) == 1 for label in left)
    ):
        renamed = title
        for gone, came in zip(left, arrived, strict=True):
            renamed = re.sub(_named(gone), lambda _, came=came: came, renamed, count=1)
    if renamed is None or len(renamed) > room:
        return None
    if any(re.search(_named(label), renamed) for label in left):
        return None
    return renamed


def _composed_title(
    block: Mapping[str, Any], card: UnitCard, period: str | None, *, most: int = _TITLE_CHARS
) -> str:
    """A title from `block`'s facts: what it measures (the words its sentence
    opens on, its `sentence_plan`'s `what` slot, else `concept_label`, else
    `measure_label`, else its shape's label), the places `card` shows, and
    `period`, whole and last, in at most `most` characters. The places give way
    before the subject does: listed as far as they fit, then counted ("12
    places"), then left out, as they are when a place has no name
    (`_places_words`). The subject is cut, at a word, only when it alone
    leaves no room for the period."""
    resolved = block.get("resolved") or {}
    heading = next(
        (
            part.get("text")
            for part in resolved.get("sentence_plan") or ()
            if isinstance(part, Mapping) and part.get("axis") == "what"
        ),
        None,
    )
    measure = (
        (heading if isinstance(heading, str) and heading.strip() else None)
        or resolved.get("concept_label")
        or resolved.get("measure_label")
        or (resolved.get("shape") or {}).get("label")
    )
    measure = str(measure) if measure else "The data"
    subject = measure[:1].upper() + measure[1:]
    tail = f", {period}" if period else ""
    room = most - len(tail)
    places = _places_words(card, block, room=room - len(subject) - 2)
    head = f"{subject}, {places}" if places else _cut_words(subject, room) or subject[:room]
    return head + tail


def _fitting(labels: list[str], room: int) -> str | None:
    """`labels` as a reader lists them in at most `room` characters: every one
    where they fit, else the first ones and "and N others". `None` when not
    even one fits."""
    whole = joined(labels, oxford=False)
    if len(whole) <= room:
        return whole
    for kept in range(len(labels) - 1, 0, -1):
        rest = len(labels) - kept
        words = joined([*labels[:kept], f"{rest} other" + ("s" if rest > 1 else "")], oxford=False)
        if len(words) <= room:
            return words
    return None


def _places_words(
    card: UnitCard, block: Mapping[str, Any], *, room: int = _TITLE_CHARS
) -> str | None:
    """The places `card` shows as a title states them in at most `room`
    characters: "France to Kenya" for a flow from one party to another, else
    every role's places in a list, each list cut to what fits (`_fitting`);
    where that does not fit, their count ("12 places"). `None` where even the
    count does not fit, or where a place has no name, since a title never
    shows a place by its ref."""
    labels = {**place_labels(block), **(card.labels or {})}
    shown = {role: refs for role, refs in drawn_places(card, block).items() if refs}
    if any(not labels.get(ref) for refs in shown.values() for ref in refs):
        return None
    named = {role: [labels[ref] for ref in refs] for role, refs in shown.items()}
    words: str | None
    whole_flow = (
        f"{joined(named.get('origin', []), oxford=False)} to "
        f"{joined(named.get('destination', []), oxford=False)}"
    )
    if set(named) == {"origin", "destination"} and len(whole_flow) <= room:
        words = whole_flow
    elif set(named) == {"origin", "destination"}:
        origin = _fitting(named["origin"], max((room - 4) // 2, 0))
        destination = (
            _fitting(named["destination"], room - 4 - len(origin)) if origin is not None else None
        )
        words = f"{origin} to {destination}" if origin and destination else None
    else:
        words = _fitting([label for labels_ in named.values() for label in labels_], room)
    if words is not None and len(words) <= room:
        return words
    count = sum(len(labels_) for labels_ in named.values())
    counted = f"{count} place" + ("s" if count != 1 else "")
    return counted if count and len(counted) <= room else None


def shown_labels(move: ChangeMove) -> set[str]:
    """The labels of every place the card showed before `move`."""
    return {o.label for p in move.offer.places or () for o in p.chosen} | set(move.old)


def changed_meta(
    name: str, text: str, *, shown: set[str], unit: str | None = None, summed: bool = False
) -> str | None:
    """A word of the card's meta after a change of years or places: the
    subtitle and the description, which the model wrote about the old years
    and places, are dropped, and an axis label is kept only when it names no
    year outside the unit's words (`unit`, `unit_said`) and none of the
    places in `shown`, the ones the card showed. On a card on a sum
    (`summed`) an axis label naming any number outside the unit's words is
    dropped too, since it can count the members the old sum added up."""
    if name in {"subtitle", "description"}:
        return None
    bare = re.sub(unit, " ", text, flags=re.IGNORECASE) if unit is not None else text
    if summed and re.search(r"\d", bare):
        return None
    if _names_a_year(text, unit) or any(
        re.search(rf"(?<!\w){re.escape(label)}(?!\w)", text) for label in shown if label
    ):
        return None
    return text
