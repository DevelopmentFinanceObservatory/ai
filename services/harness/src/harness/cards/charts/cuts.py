"""What a chart cut to some of its members states of the cut, kept as data and worded
once: the ranking that chose the members, a plan's own ranking of them, the title that ends
in the cut, and the record a card keeps of both beside the order its user chose."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, get_args

from harness.cards.frames.ranking import Direction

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


def fitted_title(subject: str, ending: str) -> str:
    """`subject`, shortened to leave `ending` room in `TITLE_CHARS`, then `ending`."""
    return f"{subject[: max(0, TITLE_CHARS - len(ending))]}{ending}"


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
    `title` stating its cut, None for a card whose title states none, and the order its
    user chose (`chosen_order`), None where the user chose none and DFO or the plan behind
    its frame orders it."""

    title: CutTitle | None = None
    chosen_order: ChosenOrder | None = None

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
        )


# The record of a card that keeps none.
NO_RECORD = CardRecord()
