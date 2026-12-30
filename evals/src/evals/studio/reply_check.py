"""The check of a turn's closing message against the figures its cards supplied."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from harness.cards.charts.reply_figures import (
    DrawnSeries,
    card_result,
    drawn_series,
    point_figure,
    series_ends,
)

from evals.studio.checks import (
    RELATIVE_CHANGE,
    REPLY_SIGNIFICANT_FIGURES,
    Citation,
    check_grounding,
    cited,
    round_significant,
)
from evals.studio.source_facts import PRICE_BASE_BEFORE, SourceFacts

# The rules `check_reply` reports a fault under.
REPLY_RULES = (
    "figure_missing",
    "number_in_no_frame",
    "value_outside_reply_figures",
    "figure_without_period",
    "series_outside_reply_figures",
)
# The rule of a finding that is no fault: a statement whose values the check
# cannot pair with one series and one year.
REPLY_UNDECIDED = "pairing_undecided"
# What the findings of a closing message come to (`reply_verdict`).
REPLY_VERDICTS = ("pass", "fail", "undecided")

# The points of a series a case may require a reply to state. `largest` and
# `smallest` are the marks of a card whose series share one period.
STATED_WHICH = ("first", "last", "at", "largest", "smallest")
_MARKS = ("largest", "smallest")
_REPLY_EXPECT_KEYS = frozenset({"states"})
_FIGURE_SPEC_KEYS = frozenset({"series", "which", "period"})

_MAGNITUDES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9, "trillions": 1e12}
# A reply names a series of a card of more series than this only for a figure.
_NAMED_SERIES_CAP = 4

_LIST_ITEM = re.compile(r"\s*(?:[-*•]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_YEAR = re.compile(r"(?<![0-9])[12][0-9]{3}(?![0-9])")
# What tells a number written as a year from an amount (`_is_year`).
_CURRENCY_BEFORE = re.compile(r"[$€£¥]\s?$")
_NEXT_WORD = re.compile(r"\s+([A-Za-z]+)")
_YEAR_WORD_BEFORE = re.compile(r"\b(?:in|for|since|from|to|between)\s+$", re.IGNORECASE)
# The price base a drawn unit names: "constant 2024 USD, donor prices".
_PRICE_BASE = re.compile(r"\bconstant\s+([0-9]{4})\b", re.IGNORECASE)
_RANGE_BEFORE = re.compile(r"[12][0-9]{3}\s*(?:-|\u2013|\u2014|to)\s*$")
_RANGE_AFTER = re.compile(r"\s*(?:-|\u2013|\u2014|to)\s*[12][0-9]{3}(?![0-9])")
# The words that make the number they come before a bound, not a value.
_BOUND = re.compile(
    r"\b(?:above|below|over|under|at least|more than|less than)\s+[^\w\s]?$", re.IGNORECASE
)


@dataclass(frozen=True)
class ReplyFault:
    """One finding of `check_reply`. A fault is a way the closing message
    departs from the figures supplied: the rule of `REPLY_RULES` it breaks,
    and what in the message breaks it. A finding under `REPLY_UNDECIDED` is
    no fault: its detail quotes a statement the check cannot decide."""

    rule: str
    detail: str

    @property
    def undecided(self) -> bool:
        return self.rule == REPLY_UNDECIDED

    def __str__(self) -> str:
        return f"reply [{self.rule}] {self.detail}"


@dataclass(frozen=True)
class ReplyCard:
    """One card a turn drew: every series it draws with every point, and
    `figures`, the values of it a reply may state, each shaped as an entry of
    a `make_charts` result's `reply_figures`."""

    title: str
    series: tuple[DrawnSeries, ...]
    figures: tuple[Mapping[str, Any], ...]
    # False when `figures` are every point drawn, for want of the ones given.
    listed: bool = True
    # True for a card on the canvas as the turn began that the turn neither
    # drew nor revised. The stream does not say whether the turn read such a
    # card again, so naming one of its series is no sign the reply reached
    # past the figures it was given, and `series_outside_reply_figures`
    # exempts it. The rule then misses a held card of more than four series
    # that the turn did read again, whose series the reply names with no
    # figure given.
    held: bool = False


def card_title(frame: Mapping[str, Any]) -> str:
    """The title a `component.created` frame's card is drawn under."""
    title = ((frame.get("payload") or {}).get("component") or {}).get("title")
    return str(title.get("text") if isinstance(title, Mapping) else title or "")


def reply_card(
    frame: Mapping[str, Any],
    *,
    returned: Mapping[str, Any] | None = None,
    on_canvas: Collection[str] = (),
    any_point: bool = False,
    held: bool = False,
) -> ReplyCard:
    """The card a `component.created` frame drew, its series read from the
    drawn payload as `make_charts` reads them. Its figures are the first of:

    - the `reply_figures` of `returned`, the card's entry in the `make_charts`
      result, when the caller holds it;
    - every point the card draws, when `any_point`: nothing says which of
      them the model was given, so any may be stated;
    - what `harness.cards.charts.reply_figures.card_result` gives a card none of whose
      series the model named: the latest value of a lone series, the largest
      and smallest of one period, or every one of five series or fewer, and
      nothing for a card whose every series is `on_canvas`, the ids drawn in
      earlier turns.

    `held` marks a card the turn neither drew nor revised (`ReplyCard.held`).
    """
    component = (frame.get("payload") or {}).get("component") or {}
    series = drawn_series(component, frame.get("fact_summary") or {})
    if returned is not None:
        figures = list(returned.get("reply_figures") or [])
    elif any_point:
        figures = [point_figure(one, point) for one in series for point in one.points]
    else:
        figures = card_result(series, on_canvas=on_canvas)["reply_figures"]
    return ReplyCard(
        title=card_title(frame),
        series=tuple(series),
        figures=tuple(figures),
        listed=returned is not None or not any_point,
        held=held,
    )


def reply_expect_problems(expect: Any) -> list[str]:
    """Why a turn's `reply` expectation is malformed. It is an object of
    `states`, a list of `{series, which, period?}` figures the closing message
    must state. `which` is one of `STATED_WHICH` and `period` goes with `at` alone. `series` names
    the series by its label or a coordinate; left out, any drawn series
    answers. A mark takes none, since a card has one largest and one smallest."""
    if not isinstance(expect, dict) or "states" not in expect:
        return ["expect.reply must be an object with a 'states' list"]
    problems = [
        f"expect.reply key {key!r} is not one the runner checks"
        for key in expect
        if key not in _REPLY_EXPECT_KEYS
    ]
    states = expect["states"]
    if not (isinstance(states, list) and all(isinstance(spec, dict) for spec in states)):
        return [*problems, "expect.reply.states must be a list of objects"]
    for spec in states:
        which = spec.get("which")
        if unknown := sorted(set(spec) - _FIGURE_SPEC_KEYS):
            problems.append(f"expect.reply.states key(s) {unknown} are not checked")
        if which not in STATED_WHICH:
            problems.append(f"expect.reply.states 'which' must be one of {list(STATED_WHICH)}")
        if "series" in spec and (
            which in _MARKS or not (isinstance(spec["series"], str) and spec["series"])
        ):
            problems.append(
                "expect.reply.states 'series' is a non-empty string, and no mark takes one"
            )
        if (which == "at") != ("period" in spec):
            problems.append("expect.reply.states 'period' is for 'at', and 'at' needs it")
    return problems


def _spec_text(spec: Mapping[str, Any]) -> str:
    return " ".join(str(spec[key]) for key in ("series", "which", "period") if key in spec)


def _series_names(series: DrawnSeries) -> set[str]:
    """What a case may call a series: its label or any of its coordinates."""
    return {name.casefold() for name in (series.label, *(series.coordinates or {}).values())}


def _required(spec: Mapping[str, Any], cards: Sequence[ReplyCard]) -> list[tuple[int, Any]]:
    """The figures that answer `spec`, each with the index of its card: the
    named point of every drawn series the spec's `series` names, of every
    drawn series when it names none, or the mark of every card that has one.
    A series' first and last are its ends by period (`series_ends`). A reply
    stating any of them states the figure."""
    found: list[tuple[int, Any]] = []
    which = spec["which"]
    for index, card in enumerate(cards):
        if which in _MARKS:
            marked = card_result(card.series)["reply_figures"]
            found += [(index, figure) for figure in marked if figure.get("mark") == which]
            continue
        for one in card.series:
            if "series" in spec and spec["series"].casefold() not in _series_names(one):
                continue
            ends = series_ends(one)
            points = {
                "first": ends[:1] if ends else [],
                "last": ends[1:] if ends else [],
                "at": [point for point in one.points if point[0] == spec.get("period")][:1],
            }[which]
            found += [(index, point_figure(one, point)) for point in points]
    return found


def _writes(citation: Citation, value: float, *, figures: int) -> bool:
    """Whether `citation` is `value` as a reply writes it: whole, rounded to
    three significant figures, or to as many decimals as the citation writes
    when it writes `figures` figures or more."""
    written = citation.value * citation.scale
    if written == value or math.isclose(
        written, round_significant(value, REPLY_SIGNIFICANT_FIGURES), rel_tol=1e-9
    ):
        return True
    return (
        citation.figures >= figures
        and round(value / citation.scale, citation.decimals) == citation.value
    )


def _states_value(
    citation: Citation, value: float, unit: Any, *, figures: int = REPLY_SIGNIFICANT_FIGURES
) -> bool:
    """`_writes` on the magnitude of `value`, read as drawn and, under a unit
    of a magnitude ("millions"), at that scale too: 441.9 in millions is
    "441.9 million". A percentage of a relative change states 100 times the
    value: 0.0204 is "2.04%"."""
    if citation.percent and unit == RELATIVE_CHANGE:
        return _writes(citation, 100 * abs(value), figures=figures)
    scale = _magnitude(unit)
    return _writes(citation, abs(value), figures=figures) or (
        scale is not None and _writes(citation, abs(value) * scale, figures=figures)
    )


def _magnitude(unit: Any) -> float | None:
    """The scale a structured unit's magnitude puts on the values drawn in it."""
    return _MAGNITUDES.get(str(unit.get("magnitude"))) if isinstance(unit, Mapping) else None


def stated_values(
    cards: Sequence[ReplyCard], states: Sequence[Mapping[str, Any]] = (), *, message: str = ""
) -> set[float]:
    """The magnitudes a reply over `cards` may state, for `check_grounding`:
    the figures each card lists and those `states` requires, whole and as a
    reply rounds them. A card whose figures are every point it draws adds
    only the points `message` states beside their own series and year, since
    any number near a point would otherwise ground."""
    points = _read(message, cards, states)[1] if message else []
    return _stated_values(cards, states, points)


def _stated_values(
    cards: Sequence[ReplyCard],
    states: Sequence[Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
) -> set[float]:
    figures = [figure for card in cards if card.listed for figure in card.figures]
    figures += [figure for spec in states for _, figure in _required(spec, cards)]
    values: set[float] = set()
    for figure in (*figures, *points):
        value = abs(float(figure["value"]))
        for scaled in {value, value * (_magnitude(figure.get("unit")) or 1.0)}:
            values |= {scaled, round_significant(scaled, REPLY_SIGNIFICANT_FIGURES)}
    return values


def _is_year(
    statement: str, start: int, citation: Citation, cards: Sequence[ReplyCard]
) -> bool | None:
    """Whether the number of `statement` at `start` is a year rather than an
    amount written in four bare digits, such as 1500, or None where nothing
    decides.

    A number written as a year is one after "constant", and otherwise unless its form makes it an amount: a
    currency sign before it, a per cent sign or the first word of a drawn
    series' unit after it ("2500 tonnes"). Otherwise the cards decide: a
    number that is a year the cards draw a point at and no value they draw
    is a year, and one that is a drawn value and no drawn year is an amount.
    Where it is both or neither, its place decides: a year after "in",
    "for", "since", "from", "to" or "between", or within a range of years
    ("2000-2023"). Anywhere else it is undecided."""
    written = citation.written.rstrip(",")
    if _YEAR.fullmatch(written) is None:
        return False
    if PRICE_BASE_BEFORE.search(statement, 0, start):
        return True
    after = statement[start + len(written) :]
    units = {
        str(one.unit).split()[0].casefold()
        for card in cards
        for one in card.series
        if isinstance(one.unit, str) and one.unit.strip()
    }
    following = _NEXT_WORD.match(after)
    if (
        _CURRENCY_BEFORE.search(statement, 0, start)
        or after.startswith("%")
        or (following and following.group(1).casefold().removesuffix("s") in units)
    ):
        return False
    year = int(citation.value)
    period = any(
        year in _period_years(at) for card in cards for one in card.series for at, _ in one.points
    )
    value = _draws(cards, citation)
    if period != value:
        return period
    placed = (
        _YEAR_WORD_BEFORE.search(statement, 0, start)
        or _RANGE_BEFORE.search(statement, 0, start)
        or _RANGE_AFTER.match(after)
    )
    return True if placed else None


def _draws(cards: Sequence[ReplyCard], citation: Citation) -> bool:
    """Whether `citation` writes a value some card draws."""
    return any(
        _states_value(citation, drawn, one.unit)
        for card in cards
        for one in card.series
        for _, drawn in one.points
    )


def _period_years(period: Any) -> set[int]:
    return {int(year) for year in _YEAR.findall(str(period))} if period is not None else set()


def _statements(message: str) -> Iterator[str]:
    """The sentences of a closing message, a list item or a heading each
    its own, without its list marker."""
    for line in message.splitlines():
        item = _LIST_ITEM.match(line)
        yield from filter(None, _SENTENCE_END.split(line[item.end() :] if item else line.strip()))


def _mentions(text: str, labels: Collection[str]) -> list[tuple[int, str]]:
    """Where `text` names each of `labels` (casefolded), as whole words, the
    longer label winning where two overlap ("South Sudan" over "Sudan")."""
    taken: list[tuple[int, int, str]] = []
    for label in sorted(labels, key=len, reverse=True):
        pattern = rf"(?<!\w){re.escape(label)}(?!\w)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if all(match.end() <= start or end <= match.start() for start, end, _ in taken):
                taken.append((match.start(), match.end(), label))
    return [(start, label) for start, _, label in sorted(taken)]


def _beside[T](
    at: int, anchors: Sequence[tuple[int, T]], breaks: Collection[int], *, direct: bool = False
) -> set[T]:
    """The anchors a value at `at` sits beside: on each side, the nearest run
    of anchors with none of `breaks`, the positions of the statement's other
    values, inside it. "68.5 years in Uganda and 63.8 years in Kenya" puts
    63.8 beside both names and 68.5 beside Uganda alone. A side whose
    nearest run lies past another value still gives that run ("from 56.1 to
    63.6 in Kenya" puts 56.1 beside Kenya), unless `direct`."""
    marks = sorted(
        [(position, anchor) for position, anchor in anchors] + [(b, None) for b in breaks],
        key=lambda mark: mark[0],
    )
    found: set[T] = set()
    for side in (reversed([m for m in marks if m[0] < at]), (m for m in marks if m[0] > at)):
        run: list[T] = []
        for _, anchor in side:
            if anchor is not None:
                run.append(anchor)
            elif run or direct:
                break
        found.update(run)
    return found


def _blocks[T](
    values: Sequence[int], anchors: Sequence[tuple[int, T]], before: Sequence[T] = ()
) -> list[tuple[list[T], list[int]]]:
    """A statement's values in blocks, each the values that follow one
    another with no anchor between them, with the run of anchors directly
    before it. `before` is the run the statement opens under."""
    marks: list[tuple[int, T | None]] = sorted(
        [*anchors, *((at, None) for at in values)], key=lambda mark: mark[0]
    )
    blocks: list[tuple[list[T], list[int]]] = []
    run = list(before)
    block: list[int] | None = None
    for at, anchor in marks:
        if anchor is None:
            if block is None:
                block = []
                blocks.append((run, block))
            block.append(at)
        else:
            run = [anchor] if block is not None else [*run, anchor]
            block = None
    return blocks


def _paired[T](
    run: Sequence[T], block: Sequence[int], fits: Callable[[int, T], bool], *, shared: Sequence[T]
) -> list[set[T]] | None:
    """The anchors each value of `block` takes from `run`, the several anchors
    written before it, or None where nothing decides. Where the run divides
    the block, names and then values pair in order, the run repeating
    ("Uganda and Kenya stood at 68.5 and 63.8"), or each name takes its
    values in turn ("Kenya and Uganda rose from 60.1 to 63.8 and from 58.0 to
    68.5"). Or every value of the block takes one anchor of `shared`
    ("compared with Kenya, South Sudan rose from 47.6 to 57.6"). The block
    is decided when `fits` accepts one of those readings for every value,
    and a value takes its anchor under each reading that fits. When none
    fits and the run divides the block, the values are held to their order.
    When none fits and the run does not divide the block, nothing decides."""
    size, repeats = len(block), len(block) // len(run)
    readings = [[anchor] * size for anchor in shared]
    if size % len(run) == 0:
        readings[:0] = [
            [run[index % len(run)] for index in range(size)],
            [run[index // repeats] for index in range(size)],
        ]
    fitting = [
        reading
        for reading in readings
        if all(fits(at, anchor) for at, anchor in zip(block, reading, strict=True))
    ]
    if fitting:
        return [set(anchors) for anchors in zip(*fitting, strict=True)]
    return None if size % len(run) else [{anchor} for anchor in readings[0]]


@dataclass(frozen=True)
class _Stated:
    """A number of a statement that writes a value of a card: where it
    starts, the figures the reply may state that it writes, and the labels
    of the series that draw it. `rough` marks a number of two figures, which
    states no figure and is held to the series and year beside it."""

    start: int
    citation: Citation
    figures: list[tuple[int, Any]]
    drawn: list[str]
    rough: bool = False


def _stated(
    statement: str,
    cards: Sequence[ReplyCard],
    allowed: Sequence[tuple[int, Any]],
    named: Collection[str],
    years: Collection[int],
) -> list[_Stated]:
    """The values `statement` states. A number of two figures is one when it
    rounds a figure of a series among `named`, the series the statement is
    about. One that rounds only figures of other series comes back with no
    figure and those series as `drawn`: it may be a value or a count ("the
    24 largest"), and nothing decides. One written as a bound ("all above
    60") states no series' value."""
    values = []
    for start, citation, structural in cited(statement):
        if start in years:
            continue
        figures = [
            entry
            for entry in allowed
            if _states_value(citation, entry[1]["value"], entry[1].get("unit"))
        ]
        drawn = sorted(
            {
                one.label
                for card in cards
                for one in card.series
                if any(_states_value(citation, value, one.unit) for _, value in one.points)
            }
        )
        rough = (
            not (figures or drawn or structural)
            and citation.figures == 2
            and not _BOUND.search(statement, 0, start)
        )
        if rough:
            rounded = [
                entry
                for entry in allowed
                if _states_value(citation, entry[1]["value"], entry[1].get("unit"), figures=2)
            ]
            figures = [entry for entry in rounded if entry[1]["series"].casefold() in named]
            drawn = sorted({figure["series"] for _, figure in rounded})
        if figures or drawn:
            values.append(_Stated(start, citation, figures, drawn, rough))
    return values


def _read(
    message: str, cards: Sequence[ReplyCard], states: Sequence[Mapping[str, Any]]
) -> tuple[list[ReplyFault], list[Mapping[str, Any]]]:
    """Every fault of `check_reply` but `number_in_no_frame`, and the points
    of the cards whose figures are every point they draw that `message`
    states beside their own series and year."""
    faults: list[ReplyFault] = []

    def key(entry: tuple[int, Any]) -> tuple[Any, ...]:
        index, figure = entry
        return index, figure["series"], figure["value"], figure.get("period")

    allowed = [(index, figure) for index, card in enumerate(cards) for figure in card.figures]
    listed = {key(entry) for entry in allowed}
    required = []
    for spec in states:
        found = _required(spec, cards)
        if not found:
            faults.append(
                ReplyFault("figure_missing", f"no card of the turn draws {_spec_text(spec)!r}")
            )
        required.append((spec, found))
        for entry in found:
            if key(entry) not in listed:
                listed.add(key(entry))
                allowed.append(entry)
    labels = {one.label.casefold() for card in cards for one in card.series if one.label}
    drawn_years = {
        year
        for card in cards
        for one in card.series
        for period, _ in one.points
        for year in _period_years(period)
    }

    price_bases = {
        base
        for card in cards
        for one in card.series
        for base in _PRICE_BASE.findall(str(one.unit or ""))
    }

    stated: dict[tuple[Any, ...], set[str]] = {}
    maybe_stated: set[tuple[Any, ...]] = set()
    points: list[Mapping[str, Any]] = []
    statements = list(_statements(message))
    named_anywhere = {label for text in statements for _, label in _mentions(text, labels)}
    earlier_years: list[int] = []
    awaiting: str | None = None
    for statement in statements:
        named = _mentions(statement, labels)
        subject = None if named else awaiting
        read = [
            (start, citation, _is_year(statement, start, citation, cards))
            for start, citation, _ in cited(statement)
        ]
        years = [
            (start, int(citation.value))
            for start, citation, year in read
            if year and not PRICE_BASE_BEFORE.search(statement, 0, start)
        ]
        unsure = [citation for _, citation, year in read if year is None]
        values = _stated(
            statement,
            cards,
            allowed,
            {label for _, label in named} | {subject or ""},
            {start for start, _, year in read if year is not False},
        )
        by_start = {value.start: value for value in values}
        other = set(_PRICE_BASE.findall(statement)) - price_bases
        if values and price_bases and other:
            faults.append(
                ReplyFault(
                    "value_outside_reply_figures",
                    f"{statement!r} states a drawn value in constant {', '.join(sorted(other))} "
                    f"prices, and the cards draw constant {', '.join(sorted(price_bases))}",
                )
            )
        starts = list(by_start)
        # What of the statement nothing decides: the number, and why.
        open_readings: list[str] = []
        if values or any(_draws(cards, citation) for citation in unsure):
            open_readings += [
                f"{citation.written} may be a year or an amount" for citation in unsure
            ]

        def of_series(at: int, label: str, by_start: dict[int, _Stated] = by_start) -> bool:
            figures = by_start[at].figures
            return not figures or any(f["series"].casefold() == label for _, f in figures)

        held = {starts[0]: {subject}} if subject and starts else {}
        skipped: set[int] = set()
        for run, block in _blocks(starts, named):
            if len(run) < 2 or len(block) < 2:
                continue
            reading = _paired(run, block, of_series, shared=run)
            if reading is None:
                skipped.update(block)
                written = ", ".join(by_start[at].citation.written for at in block)
                open_readings.append(
                    f"{written} follow {', '.join(run)}, and no one way of pairing "
                    f"{len(block)} values with {len(run)} series fits"
                )
            else:
                held.update(zip(block, reading, strict=True))

        own_of: dict[int, list[tuple[int, Any]]] = {}
        beside_of: dict[int, set[str]] = {}
        for value in values:
            if value.start in skipped:
                continue
            written = value.citation.written
            others = [other for other in starts if other != value.start]
            if value.rough and not value.figures:
                open_readings.append(
                    f"{written} rounds a figure of {', '.join(value.drawn)}, which the "
                    "statement does not name, and may be a count"
                )
                continue
            if not value.figures:
                faults.append(
                    ReplyFault(
                        "value_outside_reply_figures",
                        f"{written} is a value drawn for "
                        f"{', '.join(value.drawn)} that its card's reply_figures do not list",
                    )
                )
                continue
            beside = (
                held[value.start] if value.start in held else _beside(value.start, named, others)
            )
            own = [e for e in value.figures if e[1]["series"].casefold() in beside]
            of = sorted({figure["series"] for _, figure in value.figures})
            reached = value.start in held or bool(_beside(value.start, named, others, direct=True))
            if beside and not own and not reached:
                open_readings.append(
                    f"{written} is a figure of {', '.join(of)}, and the nearest series "
                    f"named, {', '.join(sorted(beside))}, sits past another value"
                )
                continue
            if (
                beside
                and not own
                and (
                    any(cards[index].listed for index, _ in value.figures)
                    or any(series.casefold() in named_anywhere for series in of)
                )
            ):
                faults.append(
                    ReplyFault(
                        "value_outside_reply_figures",
                        f"{written} is stated beside "
                        f"{', '.join(sorted(beside))} and is a figure of {', '.join(of)}",
                    )
                )
                continue
            if not beside and len(labels) > 1:
                open_readings.append(f"{written} sits in a statement that names no series")
                continue
            if len(beside) > 1 and value.start not in held:
                open_readings.append(
                    f"{written} sits beside {', '.join(sorted(beside))}, and nothing says which"
                )
                continue
            if beside and not own:
                open_readings.append(
                    f"{written} sits beside {', '.join(sorted(beside))} and is a point of "
                    f"{', '.join(of)}, which the message spells out nowhere"
                )
                continue
            beside_of[value.start] = beside
            own_of[value.start] = own or value.figures

        def at_year(at: int, year: int, own_of: dict[int, list[Any]] = own_of) -> bool:
            return at not in own_of or any(
                not (period := _period_years(figure.get("period"))) or year in period
                for _, figure in own_of[at]
            )

        # A year no card draws a point at dates no value: the newer year a
        # period note names beside the year served, for one.
        carried = [year for year in dict.fromkeys(earlier_years) if year in drawn_years]
        year_of: dict[int, set[int]] = {}
        for written_years, block in _blocks(starts, years, () if years else carried):
            run = [year for year in dict.fromkeys(written_years) if year in drawn_years]
            dated_here = [at for at in block if at in own_of]
            if len(run) < 2 or not dated_here or (years and len(block) < 2):
                continue
            reading = _paired(run, block, at_year, shared=run[-1:])
            if reading is not None:
                year_of.update(zip(block, reading, strict=True))
            elif not years:
                for at in dated_here:
                    del own_of[at]
                citations = ", ".join(by_start[at].citation.written for at in dated_here)
                open_readings.append(
                    f"{citations} follow a statement of {', '.join(map(str, run))}, and no one "
                    "way of pairing them with those years fits"
                )

        for start, own in own_of.items():
            value = by_start[start]
            if start in year_of:
                near = year_of[start]
            elif years:
                near = _beside(start, years, [other for other in starts if other != start])
            else:
                near = set(earlier_years)
            dated = [
                entry
                for entry in own
                if not (period := _period_years(entry[1].get("period"))) or period & near
            ]
            # A change's period holds both its years ("2015/2022"), and is at the two of them.
            spanned = any(near & drawn_years <= _period_years(e[1].get("period")) for e in dated)
            if dated and len(near & drawn_years) > 1 and start not in year_of and not spanned:
                open_readings.append(
                    f"{value.citation.written} sits beside "
                    f"{', '.join(str(year) for year in sorted(near))}, and nothing says which"
                )
                continue
            others = [other for other in starts if other != start]
            if (
                not dated
                and len({year for _, year in years}) > 1
                and start not in year_of
                and not _beside(start, years, others, direct=True)
            ):
                _, figure = own[0]
                open_readings.append(
                    f"{value.citation.written} ({figure['series']}, {figure['period']}) is "
                    f"nearest {', '.join(str(year) for year in sorted(near))}, which sits "
                    "past another value"
                )
                continue
            if not dated and years:
                _, figure = own[0]
                faults.append(
                    ReplyFault(
                        "figure_without_period",
                        f"{value.citation.written} ({figure['series']}, {figure['period']}) "
                        f"is stated beside {', '.join(str(year) for year in sorted(near))}",
                    )
                )
            if value.rough:
                continue
            for entry in dated or own:
                stated.setdefault(key(entry), set()).add(
                    "dated" if dated else "misdated" if years else "undated"
                )
            points += [
                figure
                for index, figure in dated
                if not cards[index].listed
                and figure["series"].casefold() in beside_of[start]
                and _period_years(figure.get("period")) & near
            ]
        if open_readings:
            faults.append(ReplyFault(REPLY_UNDECIDED, f"{statement!r}: {'; '.join(open_readings)}"))
            # A figure an undecided statement writes may be stated there.
            maybe_stated.update(
                key(entry) for value in values if not value.rough for entry in value.figures
            )
        earlier_years = [year for _, year in years] or earlier_years
        awaiting = named[0][1] if len({label for _, label in named}) == 1 and not values else None

    for entry in allowed:
        if stated.get(key(entry)) == {"undated"}:
            _, figure = entry
            faults.append(
                ReplyFault(
                    "figure_without_period",
                    f"{figure['series']}'s {figure['value']} is stated without its period "
                    f"{figure['period']}",
                )
            )
    faults += [
        ReplyFault("figure_missing", f"the message does not state {_spec_text(spec)!r}")
        for spec, found in required
        if found and not any(key(entry) in stated or key(entry) in maybe_stated for entry in found)
    ]
    for index, card in enumerate(cards):
        if card.held or len(card.series) <= _NAMED_SERIES_CAP:
            continue
        may = {figure["series"].casefold() for at, figure in allowed if at == index}
        outside = [one.label for one in card.series if one.label.casefold() in named_anywhere - may]
        if outside:
            faults.append(
                ReplyFault(
                    "series_outside_reply_figures",
                    f"the message names {len(outside)} of the {len(card.series)} series of "
                    f"{card.title!r} that it may state no figure of: {', '.join(outside)}",
                )
            )
    return faults, points


def check_reply(
    message: str,
    cards: Sequence[ReplyCard],
    *,
    states: Sequence[Mapping[str, Any]] = (),
    turns: Sequence[list[dict[str, Any]]] | None = None,
    sources: Sequence[SourceFacts] = (),
) -> list[ReplyFault]:
    """A turn's closing `message` against the figures its `cards` supplied:
    its findings, which `reply_verdict` sums up.

    A reply may state the `figures` of its cards and the figures `states`
    lists (valid per `reply_expect_problems`, each a point of a drawn series),
    which it must state. A number states a figure when it writes the figure's
    value as a reply rounds it. The faults, by rule:

    - `figure_missing`: a figure of `states` the message does not state.
    - `value_outside_reply_figures`: a value a card draws that is no figure of
      it, or a figure stated beside another series' name or in the prices of
      another base year.
    - `figure_without_period`: a figure stated beside a year that is not its
      period's, or stated nowhere in the message with its period.
    - `pairing_undecided`, a finding and no fault: a sentence, quoted, with a
      value the readings below pair with no one series or no one year. Such
      a value never passes by default. A figure of `states` that it writes
      is not reported missing, since it may be stated there.
    - `series_outside_reply_figures`: a card of more than four series, one of
      which the message names though no figure of it may be stated. A held
      card is exempt (`ReplyCard.held`).
    - `number_in_no_frame`: with `turns`, the conversation's frames by turn
      up to this one, a number `check_grounding` finds in no fact frame and
      among no figure the cards supplied (`stated_values`) or fact of a dataset
      it names (`sources`, `check_grounding`'s).

    A series is recognised by its label alone. The readings that decide:

    - Several names and then a multiple of as many values pair in order, or
      each name takes its values in turn, or the values are all one named
      series' (`_paired`). Several years and then values pair the same way.
    - Any other value is of the one series named beside it with no other
      value between (`_beside`), or of the one series the cards draw. It is
      at the one year beside it, or, in a sentence that names no year, at
      the year of the last sentence before it that names one, as a list item
      is under the line that introduces its list. A change is at both years of
      its period. A year no card draws a point at dates no value.
    - A sentence that names one series and states no value gives that name
      to the first value of the next sentence when that names none ("Uganda
      leads. It stood at 68.5 years.").
    - A number of two figures that rounds a figure of a series its sentence
      names is held to the series and year beside it like any other value,
      and states no figure, unless it is written as a bound ("above 60").
    - A four-digit number is a year or an amount by `_is_year`.

    Left undecided: a value beside several names or several years, a value
    in a sentence that names no series on a card of several, a value beside
    a label that is not its own where its own is spelt out nowhere or the
    label sits past another value, values under several carried years they
    do not pair with, a two-figure number that rounds a figure of a series
    the sentence does not name, and a four-digit number `_is_year` cannot
    place.
    """
    faults, points = _read(message, cards, states)
    if turns:
        here = f"turn {len(turns)}: "
        supplied = [*([set()] * (len(turns) - 1)), _stated_values(cards, states, points)]
        faults += [
            ReplyFault("number_in_no_frame", violation.removeprefix(here))
            for violation in check_grounding(list(turns), stated=supplied, sources=sources)
            if violation.startswith(here)
        ]
    return faults


def reply_verdict(findings: Iterable[ReplyFault]) -> str:
    """What the findings of one or more closing messages come to: `fail`
    when any is a fault, `undecided` when none is and a statement is
    undecided, else `pass`."""
    undecided = {finding.undecided for finding in findings}
    return "fail" if False in undecided else "undecided" if undecided else "pass"
