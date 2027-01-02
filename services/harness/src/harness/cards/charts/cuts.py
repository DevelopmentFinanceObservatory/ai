"""What a chart cut to some of its members states of the cut, kept as data and worded
once: the ranking that chose the members, a plan's own ranking of them, the title that ends
in the cut and says who the card's values leave out, and the record a card keeps of these
beside the order its user chose."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal, get_args

from harness.cards.frames.ranking import Direction
from harness.cards.plan_card.steps import SOME_LEFT_OUT

# The longest title a card takes.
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
        """The words a title, a note and a reply name the members listed in."""
        return _RANKING_WORDS[self]

    @property
    def direction(self) -> Direction:
        """The order by value the members are drawn in."""
        return "ascending" if self in {Ranking.SMALLEST, Ranking.LOWEST} else "descending"


_RANKING_WORDS: Mapping[Ranking, str] = {
    Ranking.LARGEST: "largest",
    Ranking.SMALLEST: "smallest",
    Ranking.HIGHEST: "highest",
    Ranking.LOWEST: "lowest",
    Ranking.LARGEST_OF_EITHER_SIGN: "largest, positive or negative,",
}


# How a cut is stated whose members a plan ranks by a value its card does not draw.
ANOTHER_MEASURE = "ranked by another measure"

# The room a title's subject keeps beside a clause naming who the values leave out.
_SUBJECT_CHARS = 30

# The period `harness.tools.charts._card_title` ends a title on: ", 2015 to 2023",
# ", 2023", ", 2015/16", ", 2019-04 to 2021-10", ", latest year", ", last 5 years", and the
# dashed range a model writes, ", 1960-2024" or with an en dash.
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
    """How the plan behind a frame ranks the members of one of its columns. `column` is the
    word a derived definition names that column by
    (`dfo_analysis_engine.definition.lines.column_word`), and `direction` the order by value
    it ranks in. `members` are those members, first place first, and None where the values
    the chart draws give the order themselves."""

    column: str
    direction: Direction
    members: tuple[str, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class Cut:
    """A cut as a title states it: the `drawn` members that rank first by `ranking` of
    the `holding` that hold a value at `period`. `by_own_value` is False for members a
    plan places by another value than the one they hold there."""

    drawn: int
    ranking: Ranking
    holding: int
    period: str
    by_own_value: bool = True

    @property
    def words(self) -> str:
        """The words a cut card's title ends with."""
        among = f"of {self.holding} in {self.period}"
        if self.by_own_value:
            return f" ({self.drawn} {self.ranking.words} {among})"
        return f" ({self.drawn} {among}, {ANOTHER_MEASURE})"


def shortened_subject(subject: str, room: int) -> str:
    """`subject` cut to at most `room` characters: at a word, and before a bracket the cut
    would leave open. A first word longer than `room` is cut itself."""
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
    """`subject` then the whole of `ending`, the subject shortened to fit `TITLE_CHARS`
    (`shortened_subject`)."""
    return f"{shortened_subject(subject, TITLE_CHARS - len(ending))}{ending}"


def left_out_clause(subject: str, left_out: str | None, *, ending: str) -> str:
    """The clause between a title's `subject` and its `ending` that says who the card's
    values leave out: `left_out` in its own words, or `SOME_LEFT_OUT` where those would cut
    the subject below `_SUBJECT_CHARS`. Empty for a card leaving nobody out."""
    if left_out is None:
        return ""
    room = TITLE_CHARS - len(f", {left_out}{ending}")
    named = room >= min(len(subject), _SUBJECT_CHARS)
    return f", {left_out if named else SOME_LEFT_OUT}"


def without_left_out(title: str, left_out: str) -> str:
    """`title` without the clause `left_out_clause` wrote in it."""
    for words in (left_out, SOME_LEFT_OUT):
        title = title.replace(f", {words}", "", 1)
    return title


def before_left_out(title: str, left_out: str) -> str:
    """What `title` says before the clause `left_out_clause` wrote in it, the whole of a
    title with none."""
    for words in (left_out, SOME_LEFT_OUT):
        title = title.partition(f", {words}")[0]
    return title


def _names_left_out(title: str, left_out: str) -> bool:
    """Whether `title` says who is left out in the words of `left_out`, or that some are."""
    return any(
        re.search(rf"(?<!\w){re.escape(words)}(?!\w)", title, flags=re.IGNORECASE)
        for words in (left_out, SOME_LEFT_OUT)
    )


def naming_left_out(title: str, left_out: str | None, *, cut: Cut | None = None) -> str:
    """`title` saying who the card's values leave out, before the period and the words of
    `cut` it ends in, in `TITLE_CHARS`. A title that says so already, an empty one, and one
    of a card leaving nobody out stay as they are."""
    if not title or left_out is None or _names_left_out(title, left_out):
        return title
    words = cut.words if cut is not None and title.endswith(cut.words) else ""
    lead = title.removesuffix(words)
    ending = period_tail(lead) + words
    subject = title.removesuffix(ending)
    return fitted_title(subject, left_out_clause(subject, left_out, ending=ending) + ending)


@dataclass(frozen=True, kw_only=True)
class CutTitle:
    """The title of a cut card: its `subject`, the `clause` between the subject and the
    cut, naming who its values leave out and the periods the card shows (", 2019 to 2023"),
    empty for neither, and the `cut`."""

    subject: str
    cut: Cut
    clause: str = ""

    @property
    def text(self) -> str:
        return fitted_title(self.subject, self.clause + self.cut.words)

    def naming(self, left_out: str | None) -> CutTitle:
        """This title saying who the card's values leave out, once (`left_out_clause`)."""
        if left_out is None:
            return self
        bare = replace(self, clause=without_left_out(self.clause, left_out))
        if _names_left_out(bare.text, left_out):
            return bare
        stated = left_out_clause(self.subject, left_out, ending=bare.clause + self.cut.words)
        return replace(bare, clause=stated + bare.clause)

    def parts(self, title: str) -> tuple[str, str] | None:
        """The subject and the clause of `title`, this title or another that ends in the
        words of its cut; None for a title that does not."""
        if title == self.text:
            return self.subject, self.clause
        if not title.endswith(self.cut.words):
            return None
        lead = title.removesuffix(self.cut.words)
        if self.clause and lead.endswith(self.clause):
            return lead.removesuffix(self.clause), self.clause
        return lead, ""


def cut_title(title: str, cut: Cut, *, held: CutTitle | None = None) -> CutTitle:
    """`title` as the title of a card cut by `cut`, in place of the cut it already ends
    in: the one of `held`, the title the card keeps, or `cut` itself."""
    for known in (held, CutTitle(subject="", cut=cut)):
        if known is not None and (parts := known.parts(title)) is not None:
            subject, clause = parts
            return CutTitle(subject=subject, clause=clause, cut=cut)
    return CutTitle(subject=title, cut=cut)


def subject_of(title: str, known: Iterable[CutTitle]) -> str:
    """`title` without the clause and the cut that one of the `known` titles ends in, as a
    title copied from its card does; the whole of any other title."""
    subjects = [parts[0] for one in known if (parts := one.parts(title)) is not None]
    return min(subjects, key=len, default=title)


# The order a card's user chose: a direction, or `unordered` for no order.
type ChosenOrder = Literal["ascending", "descending", "unordered"]


@dataclass(frozen=True, kw_only=True)
class CardRecord:
    """What a card keeps of how it was drawn that its stored intent does not say: the
    `title` stating its cut, None for a card whose title states none, the order its
    user chose (`chosen_order`), None where the user chose none and DFO or the plan behind
    its frame orders it, and who its values leave out (`left_out`), as its title says it,
    None for a card leaving nobody out. `period` is the period DFO wrote in the title
    ("2015 to 2023"), empty where it wrote none, and None for a card stored without it."""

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
        """The `CardRecord` `as_json` wrote; an empty one for a card that keeps none."""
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


# The record of a card that keeps none.
NO_RECORD = CardRecord()
