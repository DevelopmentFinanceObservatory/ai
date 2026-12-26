"""Which members a cut chart lists and in what order: the direction it ranks in, the words
that name the members it kept, the title that states them, a plan's ranking of them, and
the order a card's user chose."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, get_args

from harness.cards.frames.derived import Direction


class Ranking(StrEnum):
    """Which members a cut lists, as a title, a note and a reply name them. A cut that
    follows neither a plan's ranking nor an order its request states lists the `LARGEST`.
    One that follows either lists the largest or the smallest of values of zero or more,
    and the highest or the lowest where a value is negative."""

    LARGEST = "largest"
    SMALLEST = "smallest"
    HIGHEST = "highest"
    LOWEST = "lowest"

    @property
    def direction(self) -> Direction:
        """The order by value the members are drawn in."""
        return "ascending" if self in {Ranking.SMALLEST, Ranking.LOWEST} else "descending"


# How a cut is stated whose members a plan ranked by a value its card does not draw.
ANOTHER_MEASURE = "ranked by another measure"

# The longest title a card takes.
TITLE_CHARS = 120


@dataclass(frozen=True, kw_only=True)
class Cut:
    """A cut as a title states it: the `drawn` members that rank first by `ranking` of
    the `holding` that hold a value at `period`. `by_own_value` is False for members a
    plan's ranking places by another value than the one they hold at `period`."""

    drawn: int
    ranking: Ranking
    holding: int
    period: str
    by_own_value: bool = True

    @property
    def words(self) -> str:
        """The words a title ends in to state the cut."""
        among = f"of {self.holding} in {self.period}"
        if self.by_own_value:
            return f" ({self.drawn} {self.ranking} {among})"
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


@dataclass(frozen=True, kw_only=True)
class CutTitle:
    """The title of a card that states a `cut`, as data: the `subject`, then the
    `clause` naming who its values leave out, the whole its shares divide by and the periods
    it shows, empty for none, then the words of the `cut`."""

    subject: str
    cut: Cut
    clause: str = ""

    @property
    def text(self) -> str:
        """The title, at most `TITLE_CHARS` long."""
        return fitted_title(self.subject, self.clause + self.cut.words)

    def parts(self, title: str) -> tuple[str, str] | None:
        """The subject and the clause of `title`, one that ends in the words of this
        cut; None for any other title."""
        if title == self.text:
            return self.subject, self.clause
        if not title.endswith(self.cut.words):
            return None
        lead = title.removesuffix(self.cut.words)
        if self.clause and lead.endswith(self.clause):
            return lead.removesuffix(self.clause), self.clause
        return lead, ""


def cut_title(title: str, cut: Cut, *, held: CutTitle | None = None) -> CutTitle:
    """`title` stating `cut`, in place of the cut of the `held` title it ends in, or of
    the same cut. A title that ends in neither is the subject whole."""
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


@dataclass(frozen=True, kw_only=True)
class RankedMembers:
    """The `members` of the frame column `column` in the order a plan's ranking places
    them, first place first, and the `direction` it ranks values in."""

    column: str
    direction: Direction
    members: tuple[str, ...]


# The order a card's user chose: a direction, or `unordered` for no order.
type ChosenOrder = Literal["ascending", "descending", "unordered"]


@dataclass(frozen=True, kw_only=True)
class CardRecord:
    """What a card keeps of how it was drawn that its stored intent does not say: the
    `title` stating its cut, None for a card whose title states none, and the order its
    user chose (`chosen_order`), None where its user chose none and DFO or the plan behind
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
