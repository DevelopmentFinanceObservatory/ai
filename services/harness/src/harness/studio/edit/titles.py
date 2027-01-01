"""The titles and meta lines a changed card is redrawn with."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from common.reading.lists import joined
from common.reading.periods import span_words

from harness.cards.charts.cuts import (
    PERIOD_TAIL,
    naming_left_out,
    shortened_subject,
    without_left_out,
)
from harness.cards.units.card import UnitCard, drawn_places
from harness.cards.units.changes import card_unit_change, place_labels
from harness.cards.units.moves import ChangeMove, unit_pattern
from harness.cards.units.offer import served_unit
from harness.plan.search.part_reads import served_measure
from harness.wire.units import WindowChange

_ANY_YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")
# Must match the longest title `harness.tools.charts._card_title` writes.
_TITLE_CHARS = 120


def unit_said(move: ChangeMove) -> str | None:
    """The pattern of the phrases that name the card's unit, so the year in "constant 2023 US
    dollars" reads as no period. `None` where the block states no unit.
    """
    change = card_unit_change(move.card, move.block)
    if change is not None:
        return unit_pattern(change.offer.start, change.offer)
    served = served_unit(move.block)
    return unit_pattern(served, None) if served is not None else None


def _names_a_year(text: str, unit: str | None) -> bool:
    if unit is not None:
        text = re.sub(unit, " ", text, flags=re.IGNORECASE)
    return _ANY_YEAR.search(text) is not None


def _title_subject(title: str, unit: str | None = None) -> str | None:
    """`title` without the period it ends on. `None` when what is left still names a year outside
    the unit's words, such as a period the title words in another way.
    """
    subject = PERIOD_TAIL.sub("", title, count=1)
    return None if _names_a_year(subject, unit) else subject


def changed_title(title: Any, move: ChangeMove) -> str:
    """Who the card's sum leaves out is stated before the period, whole."""
    text = title if isinstance(title, str) else ""
    if move.card.left_out is None:
        return _changed_title(text, move, room=_TITLE_CHARS)
    left_out = move.card.left_out
    room = _TITLE_CHARS - len(f", {left_out}")
    changed = _changed_title(without_left_out(text, left_out), move, room=room)
    return naming_left_out(changed, left_out)


def _changed_title(text: str, move: ChangeMove, *, room: int) -> str:
    """The title of the card `move` redraws, in at most `room` characters and naming no year or
    place the card no longer shows.

    A change of years keeps the title's subject, and a change of places renames the places in it.
    Where neither can be done, the title is built from the Search block's facts. So is the title of
    a card on a sum that counts its members ("from 32 donors"), since other years or places can add
    up another number.
    """
    card = replace(move.card, places=move.places)
    summed = move.card.total is not None and _counts_members(text, move)
    if isinstance(move.change, WindowChange):
        period = span_words(move.change.start_year, move.change.end_year)
        subject = _title_subject(text, unit_said(move)) if text and not summed else None
        if subject:
            return f"{shortened_subject(subject, room - len(period) - 2)}, {period}"
        return _composed_title(move.block, card, period, most=room)
    renamed = None if summed else _renamed_places(text, move, room=room)
    if renamed is not None:
        return renamed
    tail = PERIOD_TAIL.search(text)
    window = move.offer.window
    if tail is not None:
        period = tail.group(0).removeprefix(",").strip()
    elif window is not None:
        period = span_words(window.start_year, window.end_year)
    elif move.drawn is not None:
        period = span_words(*move.drawn)
    else:
        period = None
    return _composed_title(move.block, card, period, most=room)


def _counts_members(title: str, move: ChangeMove) -> bool:
    """Whether `title` has a number outside its period, its unit's words and the years the card's
    offer spans: a count ("8 largest of 36") that another sum may not share.
    """
    subject = PERIOD_TAIL.sub("", title)
    if (unit := unit_said(move)) is not None:
        subject = re.sub(unit, " ", subject, flags=re.IGNORECASE)
    window = move.offer.window
    years = range(window.first_year, window.last_year + 1) if window is not None else range(0)
    return any(int(number) not in years for number in re.findall(r"\b\d+\b", subject))


def _named(label: str) -> str:
    return rf"(?<!\w){re.escape(label)}(?!\w)"


def _renamed_places(title: str, move: ChangeMove, *, room: int) -> str | None:
    """`title` naming the places the role now shows. `None` when it does not name the old ones,
    already names a place the change brings, or still names one the card left.
    """
    old, new = list(move.old), list(move.new)
    if not title or not old:
        return None
    left = [label for label in old if label not in new]
    arrived = [label for label in new if label not in old]
    if any(re.search(_named(label), title) for label in arrived):
        # "Aid to Kenya compared with Uganda" would read "Uganda compared with Uganda".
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
    """A title from `block`'s facts, in at most `most` characters. The period stays whole and last.
    The places give way before the subject does: listed, then counted, then left out. The subject
    is cut, at a word, only when it alone leaves no room for the period.
    """
    measure = served_measure(block) or "The data"
    subject = measure[:1].upper() + measure[1:]
    tail = f", {period}" if period else ""
    room = most - len(tail)
    places = _places_words(card, block, room=room - len(subject) - 2)
    head = f"{subject}, {places}" if places else shortened_subject(subject, room) or subject[:room]
    return head + tail


def _fitting(labels: list[str], room: int) -> str | None:
    """`labels` as a reader lists them, the first ones and "and N others" where they do not all fit,
    `None` when not even one does.
    """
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
    """The places `card` shows, each list cut to what fits, else their count ("12 places"). `None`
    where even that does not fit, or where a place has no name, since a title never shows a place
    by its ref.
    """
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
    return {o.label for p in move.offer.places or () for o in p.chosen} | set(move.old)


def changed_meta(
    name: str, text: str, *, shown: set[str], unit: str | None = None, summed: bool = False
) -> str | None:
    """A word of the card's meta after a change of years or places, `None` to drop it.

    The model wrote the subtitle and description about the old years and places, so they go. An axis
    label stays only when it names no year or place the card showed. On a sum, any other number
    drops it too, since it can count the members the old sum added up.
    """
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
