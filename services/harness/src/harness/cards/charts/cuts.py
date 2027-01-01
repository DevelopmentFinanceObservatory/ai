"""What a chart cut to some of its members states of the cut, kept as data and worded once."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal, get_args

from harness.cards.frames.ranking import Direction
from harness.cards.plan_card.steps import SOME_LEFT_OUT

TITLE_CHARS = 120


class Ranking(StrEnum):
    """Which members a cut lists, by the direction it ranks in: the one its request states,
    or the one the plan behind its frame ranks in. Of values of zero or more it lists the
    largest, or the smallest in ascending order. Where a value is negative it lists the
    highest or the lowest, and with no direction the largest whatever their sign, `LARGEST`
    when none of those is negative."""

    LARGEST = "largest"
    SMALLEST = "smallest"
    HIGHEST = "highest"
    LOWEST = "lowest"
    LARGEST_OF_EITHER_SIGN = "largest_of_either_sign"

    @property
    def words(self) -> str:
        return _RANKING_WORDS[self]

    @property
    def direction(self) -> Direction:
        return "ascending" if self in {Ranking.SMALLEST, Ranking.LOWEST} else "descending"


_RANKING_WORDS: Mapping[Ranking, str] = {
    Ranking.LARGEST: "largest",
    Ranking.SMALLEST: "smallest",
    Ranking.HIGHEST: "highest",
    Ranking.LOWEST: "lowest",
    Ranking.LARGEST_OF_EITHER_SIGN: "largest, positive or negative,",
}


# For a cut whose members a plan ranks by a value its card does not draw.
ANOTHER_MEASURE = "ranked by another measure"

# The room a title's subject keeps beside a clause naming who the values leave out.
_SUBJECT_CHARS = 30

# Must match the periods `harness.tools.charts._card_title` ends a title on, and the dashed range a
# model writes.
_PERIOD = r"\d{4}(?:/\d{2,4}|-Q[1-4]|(?:-\d{2}){1,2})?"
PERIOD_TAIL = re.compile(
    rf",\s+(?:{_PERIOD}(?:(?:\s+to\s+|\s*[-\u2013]\s*){_PERIOD})?|latest \w+|last \d+ \w+)$"
)


def period_tail(title: str) -> str:
    """The period `title` ends on with the comma before it, empty for none."""
    tail = PERIOD_TAIL.search(title)
    return "" if tail is None else tail.group(0)


@dataclass(frozen=True, kw_only=True)
class RankedMembers:
    """`members` are in rank order, and None where the values the chart draws give the order."""

    column: str
    direction: Direction
    members: tuple[str, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class Cut:
    """A cut as a title states it. `holding` counts the members with a value at `period`, and
    `by_own_value` is False where a plan places members by another value than that one.
    """

    drawn: int
    ranking: Ranking
    holding: int
    period: str
    by_own_value: bool = True

    @property
    def words(self) -> str:
        among = f"of {self.holding} in {self.period}"
        if self.by_own_value:
            return f" ({self.drawn} {self.ranking.words} {among})"
        return f" ({self.drawn} {among}, {ANOTHER_MEASURE})"


def shortened_subject(subject: str, room: int) -> str:
    """`subject` cut at a word, and before a bracket the cut would leave open."""
    room = max(room, 0)
    if len(subject) <= room:
        return subject
    cut = subject[: room + 1].rsplit(" ", 1)[0]
    if len(cut) > room:
        return subject[:room]
    opened: list[int] = []
    for at, character in enumerate(cut):
        if character in "([":
            opened.append(at)
        elif character in ")]" and opened:
            opened.pop()
    if opened:
        cut = cut[: opened[0]].strip() or cut[1:]
    return cut.rstrip(" ,;:")


def fitted_title(subject: str, ending: str) -> str:
    return f"{shortened_subject(subject, TITLE_CHARS - len(ending))}{ending}"


def left_out_clause(subject: str, left_out: str | None, *, ending: str) -> str:
    """The clause saying who the card's values leave out, or `SOME_LEFT_OUT` where the names would
    cut the subject below `_SUBJECT_CHARS`.
    """
    if left_out is None:
        return ""
    room = TITLE_CHARS - len(f", {left_out}{ending}")
    named = room >= min(len(subject), _SUBJECT_CHARS)
    return f", {left_out if named else SOME_LEFT_OUT}"


def without_left_out(title: str, left_out: str) -> str:
    for words in (left_out, SOME_LEFT_OUT):
        title = title.replace(f", {words}", "", 1)
    return title


def before_left_out(title: str, left_out: str) -> str:
    for words in (left_out, SOME_LEFT_OUT):
        title = title.partition(f", {words}")[0]
    return title


def _names_left_out(title: str, left_out: str) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(words)}(?!\w)", title, flags=re.IGNORECASE)
        for words in (left_out, SOME_LEFT_OUT)
    )


def naming_left_out(title: str, left_out: str | None, *, cut: Cut | None = None) -> str:
    """`title` saying who the card's values leave out, before the period and cut it ends in."""
    if not title or left_out is None or _names_left_out(title, left_out):
        return title
    words = cut.words if cut is not None and title.endswith(cut.words) else ""
    lead = title.removesuffix(words)
    ending = period_tail(lead) + words
    subject = title.removesuffix(ending)
    return fitted_title(subject, left_out_clause(subject, left_out, ending=ending) + ending)


@dataclass(frozen=True, kw_only=True)
class CutTitle:
    """The title of a cut card. `clause` names who its values leave out and the periods it shows."""

    subject: str
    cut: Cut
    clause: str = ""

    @property
    def text(self) -> str:
        return fitted_title(self.subject, self.clause + self.cut.words)

    def naming(self, left_out: str | None) -> CutTitle:
        if left_out is None:
            return self
        bare = replace(self, clause=without_left_out(self.clause, left_out))
        if _names_left_out(bare.text, left_out):
            return bare
        stated = left_out_clause(self.subject, left_out, ending=bare.clause + self.cut.words)
        return replace(bare, clause=stated + bare.clause)

    def parts(self, title: str) -> tuple[str, str] | None:
        """The subject and the clause of a title ending in this cut, None for any other."""
        if title == self.text:
            return self.subject, self.clause
        if not title.endswith(self.cut.words):
            return None
        lead = title.removesuffix(self.cut.words)
        if self.clause and lead.endswith(self.clause):
            return lead.removesuffix(self.clause), self.clause
        return lead, ""


def cut_title(title: str, cut: Cut, *, held: CutTitle | None = None) -> CutTitle:
    """`title` cut by `cut`, in place of the cut it already ends in: that of `held`, or `cut`
    itself.
    """
    for known in (held, CutTitle(subject="", cut=cut)):
        if known is not None and (parts := known.parts(title)) is not None:
            subject, clause = parts
            return CutTitle(subject=subject, clause=clause, cut=cut)
    return CutTitle(subject=title, cut=cut)


def subject_of(title: str, known: Iterable[CutTitle]) -> str:
    """`title` without the clause and cut of a `known` title, as one copied from its card has them."""
    subjects = [parts[0] for one in known if (parts := one.parts(title)) is not None]
    return min(subjects, key=len, default=title)


# `unordered` is the user's choice of no order.
type ChosenOrder = Literal["ascending", "descending", "unordered"]


@dataclass(frozen=True, kw_only=True)
class CardRecord:
    """What a card keeps of how it was drawn that its stored intent does not say. `period` is the
    period DFO wrote in the title, empty where it wrote none, and None for a card stored without
    it.
    """

    title: CutTitle | None = None
    chosen_order: ChosenOrder | None = None
    left_out: str | None = None
    period: str | None = None

    def as_json(self) -> dict[str, Any]:
        stored: dict[str, Any] = {}
        if self.title is not None:
            cut = self.title.cut
            stored["title"] = {
                "subject": self.title.subject,
                "clause": self.title.clause,
                "drawn": cut.drawn,
                "ranking": cut.ranking.value,
                "holding": cut.holding,
                "period": cut.period,
            }
            if not cut.by_own_value:
                stored["title"]["by_own_value"] = False
        if self.chosen_order is not None:
            stored["chosen_order"] = self.chosen_order
        if self.left_out is not None:
            stored["left_out"] = self.left_out
        if self.period is not None:
            stored["period"] = self.period
        return stored

    @classmethod
    def from_json(cls, stored: Any) -> CardRecord:
        if not isinstance(stored, Mapping):
            return cls()
        title = None
        if (kept := stored.get("title")) is not None:
            title = CutTitle(
                subject=kept["subject"],
                clause=kept["clause"],
                cut=Cut(
                    drawn=kept["drawn"],
                    ranking=Ranking(kept["ranking"]),
                    holding=kept["holding"],
                    period=kept["period"],
                    by_own_value=kept.get("by_own_value", True),
                ),
            )
        chosen = stored.get("chosen_order")
        return cls(
            title=title,
            chosen_order=chosen if chosen in get_args(ChosenOrder.__value__) else None,
            left_out=stored.get("left_out"),
            period=stored.get("period"),
        )


NO_RECORD = CardRecord()
