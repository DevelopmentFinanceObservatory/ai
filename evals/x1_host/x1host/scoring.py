"""Scoring a host's reply: its figures against a task's key figures, and its
naming of a ranking's first member. No model reads the reply.

A figure matches a target when the target lies within 1% of it, or, for a figure
showing at least two significant figures, within half a unit of its last digit
("$1.4 billion" matches 1,437,013,379; "$1 billion" does not). Signs are ignored,
since a reply states a fall as a positive figure beside a verb. Bare years are no
figures. A figure is read as a ratio and as a percentage (`readings`): a percentage
target matches a figure carrying `%`, "per cent" or "percent", or a bare fraction
(no scale word, no currency sign) of a hundredth of it ("0.27" for 27%); any other
target matches the figure, or a percentage of 100 times its value ("27%" for 0.27). A figure in a Markdown table with no scale word of its own takes the
multiplier its column's header cell names ("Debt (US$ million)", "USD mn",
"US$ m"), else its row's label cells, else the line above the table ("in current
US$ millions:"): the last scale word that follows no number. A title naming a
percentage, a growth, a ratio, a share or a per-person value stops the search, so
such a column is never scaled.

A target value at a period matches only a figure the reply gives that period. A
year is a bare four-digit number from 1900 to 2100, "FY2022", or the end of a short
span ("2015-22", "2021/22"); "2022-12" and "2015-01-31" are dates and give only
their first year. "2015 to 2022", "between 2015 and 2022", "the seven years to
2022" and "since 2015" (ending at the latest other year near it) are spans. In a
Markdown table a figure has the years of its cell; else of a row label holding only
years ("2010"); else of its column header holding only years ("2016"); else any its
header names ("GDP (constant 2015 USD)") or a row label names ("US (2015 est.)");
else those of the heading above. Elsewhere each run of years in a clause (a
sentence cut after `.`, `!` or `?`, with a parenthesis holding a figure of its own
as a clause apart) dates one marked figure (a unit, decimals, a comma or `%`, so
"the 24 largest in 2022" leaves 24 undated): first the one just before it, unless
another run dates it or ",", ";" or ":" stands between ("$369 million at the end
of 2010"), then, for each run left, the next undated one after it ("In 2015 and
2016 ... $61m and $70m"; "FY2022: $5 million"). A figure no run dates takes the years of the last heading above it
(a Markdown heading, or a line holding years and no figure that ends in ":" or
holds nothing else). Else, in a clause holding years, it meets only a
span whose ends are among them ("a decline of 23.3%" beside "from 2023 to 2025");
in a clause holding none it matches at any period. A target at one year needs that
year among the figure's years, and no figure dated by a span meets it, even at one
of its ends; a target over a span (`2015/2022`) needs its first and last year. A
card point's period label ("2023", "2019/2022", "2015-06") reads the same way. A key figure stored without periods matches as every figure did
before periods were kept.

Shapes the reader does not date: an unmarked prose figure ("825 in 2015") takes no
year; "2008-09" and "2021/22" read as spans and meet no single year; words that set a
period without a year ("last year", "Q3") are not read; and only Markdown pipe tables
count, read from their first header row.
"""

from __future__ import annotations

import itertools
import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from x1host.key_figures import Key, KeyFigure
    from x1host.trace import CaseTrace

TOLERANCE = 0.01
ALIASES_FILE = Path(__file__).resolve().parent.parent / "aliases.json"

_NUMBER = re.compile(
    r"(?P<pre>[$€£]\s?)?(?<![\w.])(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"(?:[eE](?P<exp>[+-]?\d+))?"
    r"(?:\s*(?P<scale>trillion|billion|million|thousand|tn|bn|mn|[TBMK](?![A-Za-z])))?"
    r"(?P<pct>\s*(?:%|per ?cent\b|percent\b))?",
    re.IGNORECASE,
)
# A change in percentage points: "0.5 percentage points", "0.5pp", "3 points".
_POINTS = re.compile(r"\s*(?:percentage[- ]points?|pp|points?)\b", re.IGNORECASE)
_SCALES = {
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


@dataclass(frozen=True)
class Figure:
    """A number as a reply shows it: its value, half a unit of its last digit, the
    significant figures it shows, its text, whether it is a percentage, whether it
    is marked as data: decimals, thousands commas, a scale word, a currency sign, a
    percent sign or points, the scale word's multiplier (1 where it has none), and
    whether it is a change in percentage points (`_POINTS`)."""

    value: float
    half_unit: float
    significant: int
    shown: str
    percent: bool
    marked: bool
    scale: float = 1.0
    points: bool = False


def _power(exp: str | None) -> float | None:
    """10 to the power `exp`, or `None` beyond float range."""
    if not exp:
        return 1.0
    power = int(exp)
    return 10.0**power if -307 <= power <= 308 else None


_YEAR = r"(?:19|20)\d{2}"
_SHORT_SPAN = re.compile(
    rf"(?<!\d)({_YEAR})\s*[-\u2013\u2014/]\s*(\d{{2}})(?![\d%]|[.,]\d|\s*[-/]\s*\d)"
)
_DATE = re.compile(rf"(?<!\d)({_YEAR})-\d{{2}}-\d{{2}}(?!\d)")
_FISCAL = re.compile(rf"\bFY({_YEAR})\b")
_COUNTS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
_YEARS_TO = re.compile(
    rf"\b(?:over|in|during|across)\s+the\s+(?:past\s+|last\s+|previous\s+)?"
    rf"(?P<n>\d{{1,2}}|{'|'.join(_COUNTS)})\s+years?\s+"
    rf"(?:to|through|until|ending(?:\s+in)?)\s+(?P<end>{_YEAR})\b",
    re.IGNORECASE,
)
_SINCE = re.compile(rf"\bsince\s+({_YEAR})\b", re.IGNORECASE)
_SPAN_LINK = re.compile(r"\s*(?:[-\u2013\u2014/]|to|through|until)\s*", re.IGNORECASE)
_BETWEEN = re.compile(r"\bbetween\s*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s)")
_SCALE_WORD = re.compile(
    r"\b(trillion|billion|million|thousand|bn|mn|tn)s?\b"
    r"|(?:US\$|USD|\$|€|£|EUR|GBP)\s?(m|b|k|t)\b",
    re.IGNORECASE,
)
_RATIO_HEADER = re.compile(
    r"%|\bper ?cent|\bpercent|growth|ratio|share|per (?:person|capita|head)|[a-z]/[a-z]",
    re.IGNORECASE,
)
_PERCENT_HEADER = re.compile(r"%|\bper ?cent", re.IGNORECASE)
_HEADING_ONLY = re.compile(r"[\s*_#>:()\[\]\-\u2013\u2014/,]*")
_SEPARATOR_CELL = re.compile(r"\s*:?-+:?\s*")

type _Span = tuple[int, int]


@dataclass(frozen=True)
class _Years:
    """Years written together: one year, a span ("2015 to 2022", "2021/22",
    "FY2022", "the seven years to 2022"), or "since 2015" (`since`), whose end is
    the latest other year around it."""

    span: _Span
    years: frozenset[int]
    since: bool = False


@dataclass(frozen=True)
class _Place:
    """The years a reply gives a figure. `span_only` marks years that meet only a
    span both of whose ends they hold: those of a span ("2015 to 2022"), or those
    of a clause that gave the figure none of its own."""

    years: frozenset[int] = frozenset()
    span_only: bool = False


def _read(text: str) -> tuple[list[tuple[_Span, Figure]], list[_Years]]:
    """Every number in `text` that is not a year, and every run of years, each with
    where it stands."""
    found: list[tuple[_Span, Figure]] = []
    runs: list[_Years] = []
    for match in _NUMBER.finditer(text):
        whole, decimals = match["int"].replace(",", ""), match["dec"] or ""
        power = _power(match["exp"])
        if power is None:
            continue
        scale = _SCALES[match["scale"].lower()] if match["scale"] else 1.0
        value = float(f"{whole}.{decimals}" if decimals else whole) * scale * power
        if (
            not decimals
            and "," not in match["int"]
            and not match["scale"]
            and 1900 <= value <= 2100
        ):
            runs.append(_Years(match.span(), frozenset({int(value)})))
            continue
        points = not match["pct"] and _POINTS.match(text, match.end()) is not None
        found.append(
            (
                match.span(),
                Figure(
                    value=value,
                    half_unit=0.5 * 10.0 ** -len(decimals) * scale * power,
                    significant=len((whole + decimals).lstrip("0")),
                    shown=match.group(0).strip(),
                    percent=bool(match["pct"]),
                    marked=bool(
                        decimals
                        or "," in match["int"]
                        or match["scale"]
                        or match["pre"]
                        or match["pct"]
                        or points
                    ),
                    scale=scale,
                    points=points,
                ),
            )
        )
    for match in _SHORT_SPAN.finditer(text):
        first, last = int(match[1]), int(match[2])
        # "2022-12" or "2015-06" is a month: a span's end comes after its start.
        span = last > first % 100
        runs.append(
            _Years(match.span(), frozenset({first, first // 100 * 100 + last} if span else {first}))
        )
    runs += [_Years(m.span(), frozenset({int(m[1])})) for m in _DATE.finditer(text)]
    runs += [_Years(m.span(), frozenset({int(m[1])})) for m in _FISCAL.finditer(text)]
    for match in _YEARS_TO.finditer(text):
        count = match["n"].lower()
        n = int(count) if count.isdigit() else _COUNTS[count]
        end = int(match["end"])
        runs.append(_Years(match.span(), frozenset({end - n, end})))
    runs += [_Years(m.span(), frozenset({int(m[1])}), since=True) for m in _SINCE.finditer(text)]
    # A run inside a longer one ("2021" of "2021/22") is part of it.
    runs.sort(key=lambda r: (r.span[0], -(r.span[1] - r.span[0])))
    kept: list[_Years] = []
    for run in runs:
        if kept and run.span[1] <= kept[-1].span[1]:
            continue
        kept.append(run)
    found = [
        (span, figure)
        for span, figure in found
        if not any(r.span[0] <= span[0] < r.span[1] for r in kept)
    ]
    return found, _linked(text, kept)


def _percent_cells(text: str) -> list[_Span]:
    """Each body cell of a Markdown table in `text` whose column header names a
    percentage ("Nigeria (% of GDP)", "Share, percent")."""
    spans: list[_Span] = []
    header: list[str] | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if not line.lstrip().startswith("|"):
            header = None
        elif header is None:
            header = [cell for _, cell in _cells(line, offset)]
        else:
            spans += [
                span
                for column, (span, _) in enumerate(_cells(line, offset))
                if column < len(header) and _PERCENT_HEADER.search(header[column])
            ]
        offset += len(line)
    return spans


def numbers(text: str) -> list[tuple[_Span, Figure]]:
    """Every number in `text` that is not a year, with where it stands. A bare
    number (no scale word, no currency sign) in a table column whose header names a
    percentage is read as one: "53.9" under "Nigeria (% of GDP)" is 53.9%."""
    found, _ = _read(text)
    cells = _percent_cells(text)
    return [
        (
            span,
            replace(figure, percent=True, marked=True)
            if not figure.percent
            and figure.scale == 1.0
            and figure.shown[:1] not in "$€£"
            and any(a <= span[0] < b for a, b in cells)
            else figure,
        )
        for span, figure in found
    ]


def _linked(text: str, runs: Sequence[_Years]) -> list[_Years]:
    """`runs` with each "2015 to 2022", "2015-2022" or "between 2015 and 2022" made
    one."""
    linked: list[_Years] = []
    for run in runs:
        if linked and not linked[-1].since and not run.since:
            last = linked[-1]
            between = text[last.span[1] : run.span[0]]
            if _SPAN_LINK.fullmatch(between) or (
                between.strip().lower() == "and" and _BETWEEN.search(text[: last.span[0]])
            ):
                linked[-1] = _Years((last.span[0], run.span[1]), last.years | run.years)
                continue
        linked.append(run)
    return linked


def _spot(runs: Sequence[_Years]) -> _Place:
    """The place `runs` give: their years, a span's only when every run is one."""
    return _Place(
        frozenset().union(*(run.years for run in runs)),
        span_only=bool(runs) and all(len(run.years) > 1 for run in runs),
    )


def _text_place(text: str) -> _Place:
    return _spot(_read(text)[1])


def figures(text: str) -> list[Figure]:
    """Every number in `text` that is not a year."""
    return [figure for _, figure in _read(text)[0]]


def _years(text: str) -> frozenset[int]:
    return frozenset().union(*(run.years for run in _read(text)[1]))


def _cells(line: str, offset: int) -> list[tuple[_Span, str]]:
    return [((offset + m.start(), offset + m.end()), m[0]) for m in re.finditer(r"[^|]+", line)]


def _unit_scale(text: str) -> float | None:
    """The multiplier `text` names ("US$ millions", "USD mn", "US$ m"): its last
    scale word that follows no number of its own, else `None`."""
    bare = _NUMBER.sub(lambda m: " " * len(m[0]), text)
    words = [m[1] or m[2] for m in _SCALE_WORD.finditer(bare)]
    return _SCALES[words[-1].lower()] if words else None


def _scale(*titles: str) -> float:
    """The multiplier the first of `titles` (a column header, a row label, the line
    above the table) that names one sets. A title naming a percentage, a growth, a
    ratio, a share or a per-person value stops the search: its figures are no
    levels."""
    for title in titles:
        if (scale := _unit_scale(title)) is not None:
            return scale
        if _RATIO_HEADER.search(title):
            return 1.0
    return 1.0


type _Cell = tuple[_Span, _Place, float]


def _table_places(rows: Sequence[tuple[int, str]], heading: str, context: _Place) -> list[_Cell]:
    """Each cell of a Markdown table with its place and multiplier. A cell's years
    are its own; else those of a row label that holds only years ("2015"); else
    those of its column header holding only years ("2016"); else any its header
    names ("Debt, 2022"); else any a row label names ("US (2015 est.)"); else
    `context`. "GDP (constant 2015 USD)" thus yields to a row's "2010"."""
    header = _cells(rows[0][1], rows[0][0])
    places: list[_Cell] = [(span, _text_place(cell), 1.0) for span, cell in header]
    for offset, line in rows[1:]:
        cells = _cells(line, offset)
        if all(_SEPARATOR_CELL.fullmatch(cell) or not cell.strip() for _, cell in cells):
            continue
        labels = [cell for _, cell in cells if not figures(cell)]
        label_periods = _spot([r for cell in labels if _is_period(cell) for r in _read(cell)[1]])
        label_years = _spot([r for cell in labels for r in _read(cell)[1]])
        for column, (span, cell) in enumerate(cells):
            title = header[column][1] if column < len(header) else ""
            header_place = _text_place(title)
            choices = (
                _text_place(cell),
                label_periods,
                header_place if _is_period(title) else _Place(),
                header_place,
                label_years,
                context,
            )
            place = next((c for c in choices if c.years), _Place())
            scale = _scale(title, " ".join(labels), heading)
            places.append((span, place, scale))
    return places


def _is_period(cell: str) -> bool:
    """Whether `cell` holds years and nothing else ("2015", "**FY2022**",
    "2015-2022")."""
    runs = _read(cell)[1]
    rest = "".join(
        ch for i, ch in enumerate(cell) if not any(r.span[0] <= i < r.span[1] for r in runs)
    )
    return bool(runs) and _HEADING_ONLY.fullmatch(rest.replace("FY", "")) is not None


def _is_heading(line: str, spans: Sequence[_Span]) -> bool:
    """Whether `line`, holding no figure, dates the lines under it with the years at
    `spans` (offsets in `line`): a Markdown heading, or a line holding years that
    ends in ":" or holds nothing else."""
    stripped = line.strip()
    if stripped.startswith("#"):
        return True
    if not spans:
        return False
    if stripped.rstrip("*_ ").endswith(":"):
        return True
    rest = "".join(ch for i, ch in enumerate(line) if not any(a <= i < b for a, b in spans))
    return _HEADING_ONLY.fullmatch(rest.replace("FY", "")) is not None


def _sentence_places(
    text: str,
    found: Sequence[tuple[_Span, Figure]],
    runs: Sequence[_Years],
    context: _Place,
) -> list[_Place]:
    """The places of one clause's figures (`found`), given its runs of years.

    Only a marked figure (a unit, decimals, a comma or `%`) takes a run's years, so
    "the 24 largest in 2022" leaves 24 undated. First each run dates the marked
    figure just before it, unless another run did, or ",", ";" or ":" stands
    between them ("$369 million at the end of 2010"). Then each run left dates the
    next marked figure after it not yet dated ("In 2015 and 2016 ... $61m and
    $70m"; "FY2022: $5 million"). A figure no run dates takes `context`, the years
    of the heading above; with none, the years of its clause, which meet only a
    span ("fell from $37.9bn in 2023 to $29.1bn in 2025, a decline of 23.3%"), or
    no years where its clause holds none.
    """
    every = frozenset().union(context.years, *(run.years for run in runs))
    marked = [i for i, (_, figure) in enumerate(found) if figure.marked]
    dated: dict[int, frozenset[int]] = {}
    left: list[tuple[_Years, frozenset[int]]] = []
    for run in runs:
        years = run.years
        if run.since and (later := [y for y in every if y > min(run.years)]):
            years = years | {max(later)}
        before = [i for i in marked if found[i][0][1] <= run.span[0]]
        if (
            before
            and before[-1] not in dated
            and not re.search(r"[,;:]", text[found[before[-1]][0][1] : run.span[0]])
        ):
            dated[before[-1]] = years
        else:
            left.append((run, years))
    for run, years in left:
        after = [i for i in marked if found[i][0][0] >= run.span[1] and i not in dated]
        if after:
            dated[after[0]] = years
    places = []
    for i in range(len(found)):
        if i in dated:
            places.append(_Place(dated[i], span_only=len(dated[i]) > 1))
        elif context.years:
            places.append(context)
        else:
            places.append(_Place(frozenset().union(*(r.years for r in runs)), span_only=True))
    return places


def _within(span: _Span, clause: Sequence[_Span]) -> bool:
    return any(a <= span[0] < b for a, b in clause)


def _clauses(
    start: int, end: int, text: str, inside: Callable[[int, int], list[int]]
) -> list[list[_Span]]:
    """The clauses of the sentence at `start`..`end`: each parenthesis that holds a
    figure of its own ("$175.5 billion (up from $175.4bn in 2020)"), and the rest.
    A parenthesis holding only a year ("$5 million (2022)") stays in the rest."""
    own = [
        (start + m.start(), start + m.end())
        for m in re.finditer(r"\([^()]*\)", text[start:end])
        if inside(start + m.start(), start + m.end())
    ]
    rest: list[_Span] = []
    at = start
    for a, b in own:
        rest.append((at, a))
        at = b
    rest.append((at, end))
    return [*([paren] for paren in own), rest]


def _stated(text: str) -> list[tuple[Figure, _Place]]:
    """Every figure in `text`, in order, with its place, scaled by its table's
    multiplier."""
    runs = _read(text)[1]
    found = numbers(text)
    place: dict[int, _Place] = {}
    lines: list[tuple[int, str]] = []
    end = 0
    for line in text.splitlines(keepends=True):
        lines.append((end, line))
        end += len(line)
    table: list[tuple[int, str]] = []
    heading = ""
    context = _Place()

    def inside(a: int, b: int) -> list[int]:
        return [i for i, (span, _) in enumerate(found) if a <= span[0] < b]

    for offset, line in [*lines, (end, "")]:
        if line.lstrip().startswith("|"):
            table.append((offset, line))
            continue
        if table:
            for (a, b), cell_place, scale in _table_places(table, heading, context):
                for i in inside(a, b):
                    place[i] = cell_place
                    span, figure = found[i]
                    if scale != 1.0 and figure.scale == 1.0 and not figure.percent:
                        found[i] = (
                            span,
                            replace(
                                figure,
                                value=figure.value * scale,
                                half_unit=figure.half_unit * scale,
                            ),
                        )
            table = []
        if not line.strip():
            continue
        heading = line
        here = [r for r in runs if offset <= r.span[0] < offset + len(line)]
        spans = [(r.span[0] - offset, r.span[1] - offset) for r in here]
        if not inside(offset, offset + len(line)) and _is_heading(line, spans):
            context = _spot(here)
            continue
        cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(line)), len(line)]
        for a, b in itertools.pairwise(cuts):
            for clause in _clauses(offset + a, offset + b, text, inside):
                members = [
                    i for i in inside(offset + a, offset + b) if _within(found[i][0], clause)
                ]
                clause_runs = [r for r in here if _within(r.span, clause)]
                places = _sentence_places(text, [found[i] for i in members], clause_runs, context)
                place.update(zip(members, places, strict=True))
    return [(figure, place.get(i, _Place())) for i, (_, figure) in enumerate(found)]


def _at_period(place: _Place, period: str | None) -> bool:
    """Whether a figure at `place` may stand at `period`."""
    wanted = {int(y) for y in re.findall(r"(?<!\d)\d{4}(?!\d)", period or "")}
    if not wanted or not place.years:
        return True
    if place.span_only:
        return len(wanted) > 1 and wanted <= place.years
    return wanted <= place.years


def period_agrees(stated: str | None, period: str | None) -> bool:
    """Whether a value given at `stated` (a period label such as "2015" or
    "2015/2022", or `None`) may stand at `period`, under the rule above. A month or
    a day ("2001-12", "2015-01-31") stands in its year."""
    if stated is not None and (day := re.fullmatch(r"(\d{4})-\d{2}(?:-\d{2})?", stated)):
        stated = day[1]
    return _at_period(_text_place(stated or ""), period)


def _matches(figure: Figure, target: float, tolerance: float) -> bool:
    gap = abs(abs(figure.value) - abs(target))
    return bool(target) and (
        gap <= tolerance * abs(target) or (figure.significant >= 2 and gap <= figure.half_unit)
    )


def readings(figure: Figure, *, percent: bool) -> list[Figure]:
    """The values `figure` stands for against a percentage target (`percent`) or any
    other: a percentage as itself, a bare fraction (no scale word, no currency sign)
    as 100 times itself; any figure as itself, a percentage also as a hundredth. A
    change in points stands for none: it is a change, and no key figure or no-harm
    reference is a change in points."""
    if figure.points:
        return []
    if percent:
        if figure.percent:
            return [figure]
        if figure.scale == 1.0 and figure.shown[:1] not in "$€£":
            return [replace(figure, value=figure.value * 100, half_unit=figure.half_unit * 100)]
        return []
    if figure.percent:
        return [figure, replace(figure, value=figure.value / 100, half_unit=figure.half_unit / 100)]
    return [figure]


def _first_match(
    targets: Sequence[float],
    answer: str,
    *,
    percent: bool,
    periods: Sequence[str | None] = (),
    tolerance: float = TOLERANCE,
) -> str | None:
    """The first figure in `answer` within `tolerance` of a target, at the target's
    period where `periods` gives one (`periods[i]` for `targets[i]`)."""
    for figure, place in _stated(answer):
        if any(
            _matches(reading, target, tolerance)
            and _at_period(place, periods[i] if i < len(periods) else None)
            for reading in readings(figure, percent=percent)
            for i, target in enumerate(targets)
        ):
            return figure.shown
    return None


def match_figure(target: KeyFigure, answer: str) -> str | None:
    """The first figure in `answer` that matches one of `target`'s values at its
    period, as shown."""
    return _first_match(target.values, answer, percent=target.percent, periods=target.periods)


@cache
def _alias_table() -> dict[str, list[str]]:
    return json.loads(ALIASES_FILE.read_text())["members"]


def member_aliases(member: str) -> list[str]:
    """The names a reply may give `member`. A member with no entry that is no
    country takes its id split at capitals ("GlobalFund" reads "Global Fund").

    Raises:
        KeyError: `member` is a country the table lacks.
    """
    table = _alias_table()
    if member in table:
        return table[member]
    if member.startswith("country/") or "/" in member:
        raise KeyError(member)
    return [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", member)]


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def member_named(member: str, answer: str) -> bool:
    """Whether `answer` names `member` as a whole word. An alias of three capitals or
    fewer ("US", "IDA") matches in capitals only, so "give us" is no match."""
    text = _plain(answer)
    for alias in member_aliases(member):
        plain = _plain(alias)
        exact = len(plain) <= 4 and plain.isupper()
        pattern = rf"(?<!\w){re.escape(plain)}(?!\w)"
        if re.search(pattern, text, 0 if exact else re.IGNORECASE):
            return True
    return False


@dataclass(frozen=True)
class TaskScore:
    """Whether a reply passed, the figure it matched for each key figure (`None` for
    a miss), whether it named each key figure's member, and which group of the key
    these are for (`key_pass`)."""

    passed: bool
    matched: tuple[str | None, ...]
    named: tuple[bool, ...]
    group: int = 0


def task_pass(key_figures: Sequence[KeyFigure], answer: str) -> TaskScore:
    """A reply passes when it states every key figure and names every first member."""
    matched = tuple(match_figure(figure, answer) for figure in key_figures)
    named = tuple(
        any(member_named(member, answer) for member in figure.members) if figure.members else True
        for figure in key_figures
    )
    return TaskScore(
        passed=bool(key_figures) and all(m is not None for m in matched) and all(named),
        matched=matched,
        named=named,
    )


def key_pass(key: Key, answer: str) -> TaskScore:
    """A reply passes a key when it passes any one of its groups (`task_pass`). The
    score is the first group passed, else the first group's."""
    scores = [replace(task_pass(group, answer), group=i) for i, group in enumerate(key)]
    if not scores:
        return TaskScore(passed=False, matched=(), named=())
    return next((score for score in scores if score.passed), scores[0])


def case_pass(case: Mapping[str, Any], answer: str) -> bool:
    """Whether `answer` states a no-harm case's reference `value` or `alternative`,
    under the case's tolerance; a reference whose unit starts "percent" is a
    percentage target."""
    reference = case["reference"]
    targets = [float(reference["value"])]
    if isinstance(reference.get("alternative"), Mapping) and "value" in reference["alternative"]:
        targets.append(float(reference["alternative"]["value"]))
    percent = str(reference.get("unit") or "").lower().startswith("percent")
    tolerance = float(reference.get("tolerance", TOLERANCE))
    return _first_match(targets, answer, percent=percent, tolerance=tolerance) is not None


def figure_grounding(trace: CaseTrace) -> dict[str, Any]:
    """How many of the reply's figures some successful tool result holds, within the
    rounding the reply shows or 0.5%. A figure no result holds was computed by the
    model or brought from outside the run."""
    held: list[float] = []
    for call in trace.calls:
        if call.ok:
            for figure in figures(call.result_text):
                held += [figure.value, figure.value * 100]
    shown = [f for f in figures(trace.answer or "") if f.marked]
    ungrounded = [
        f.shown
        for f in shown
        if not any(abs(f.value - v) <= max(f.half_unit, 0.005 * abs(v)) for v in held)
    ]
    return {
        "figures": len(shown),
        "grounded": len(shown) - len(ungrounded),
        "ungrounded": ungrounded[:12],
    }
