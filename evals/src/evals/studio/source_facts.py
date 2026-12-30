"""What a reply may quote that no frame carries: the years, counts and dates of a
dataset's own record, and the values a drawn calculation took in.

The stream shows a `sources` read as one line cut to a fixed length
(`harness.studio.translate.details.sources_detail`), and leaves out the dates a dataset's
documentation states, so a reply can quote a true year that no frame carries. A
live run therefore reads the same text again, through the tool the agent called
(`read_turn_facts`), and only for a turn that called it. `quoted` then says
which numbers of the reply are facts of the dataset it was naming:

- a year is the first or last of the range the catalogue gives a dataset, in a block
  of the message that names the dataset (`_blocks`);
- a date is one that dataset's documentation states, read in that turn, after its
  name and before the next one, and matches whole: a right year with a wrong day
  grounds nothing.

`noted` does the same for the note a card of the turn carries (`warnings`): a year
the note states, anywhere in the reply, or a count followed by the word that follows
it there.

A card of a calculation carries its result alone, and the reply can state the amounts
behind it: the two a share was divided from, the two ends of a growth.
`read_turn_facts` reads those too (`SourceFacts.operands`), from the versions of the
datasets the card names, each amount with its period. `checks` grounds one only beside
its own year. A sum took in amounts that a reply could give for the sum, so of a card with
one only the amounts of its shares count, which come after the summing.

`quoted` and `noted` answer with positions in the message, so a year or date that is true of one
dataset grounds nowhere else.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from common.materialisation.records.record_lookup import record_lookup_client
from common.reading.share_amounts import ShareAmounts, stated_amounts
from data_mcp.server import mcp
from fastmcp import Client

SOURCES = "sources"

# The most series a dataset may hold for its values to count as a calculation's operands.
# Past it, some value would lie near any number a reply invents.
_MAX_OPERAND_SERIES = 4

# A dataset's line in the catalogue: `- label [ref] (years; cadence; licence) -- text`.
_CATALOGUE_LINE = re.compile(
    r"^- (?P<label>.+?) \[(?P<ref>[^\]]+)\](?: \((?:(?P<first>\d{4})(?:-(?P<last>\d{4}))?(?=[;)]))?)?"
)
_HEADING = re.compile(r"^# (?P<label>.+?) \[[^\]]+\]\s*$", re.MULTILINE)

_MONTHS = [name.lower() for name in calendar.month_name[1:]]
_MONTH = "|".join(_MONTHS)
# A day, or the month a publisher's next release is expected in: 2026-12-28, 2027-01,
# 28 December 2026, December 28, 2026, January 2027.
_DATE = re.compile(
    r"(?<![\d-])(?P<iso_year>\d{4})-(?P<iso_month>\d{2})(?:-(?P<iso_day>\d{2}))?(?![\d-])"
    rf"|\b(?:(?P<day>\d{{1,2}})\s+)?(?P<month>{_MONTH})\s+(?P<year>\d{{4}})\b"
    rf"|\b(?P<us_month>{_MONTH})\s+(?P<us_day>\d{{1,2}}),?\s+(?P<us_year>\d{{4}})\b",
    re.IGNORECASE,
)
# (year, month, day), the day `None` for a month alone.
type Day = tuple[int, int, int | None]

# A sentence's end, and a line's, which ends one too.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")

# Four digits that are no amount: no currency sign before them, no decimals, per cent or
# scale word after them. A hyphen before them joins a range ("1970-2033"), and is no minus.
YEAR = re.compile(
    r"(?<![\d.,$€£])(?<![$€£]\s)(?<!(?<!\w)-)\d{4}"
    r"(?!\d|[.,]\d|\s?%|\s?(?:per\s?cent|thousand|million|billion|trillion|mn|bn|tn)\b)",
    re.IGNORECASE,
)
# What makes the year after it that of a price base, "constant 2024 US dollars", which dates
# no figure.
PRICE_BASE_BEFORE = re.compile(r"\bconstant\s+$", re.IGNORECASE)
# A count and the word after it, when that is no scale or function word, which would not
# say what is counted.
_COUNT = re.compile(
    r"(?<![\d.,$€£])(?P<count>\d[\d,]*)[*_]*\s+[*_]*"
    r"(?!(?:percent|per|thousand|million|billion|trillion|an?|and|are|as|at|but|by|for|from|had"
    r"|has|have|in|is|it|of|on|or|than|that|the|these|this|those|to|was|were|which|who|with)\b)"
    r"(?P<word>[a-z]+)",
    re.IGNORECASE,
)

# A line that opens a list item or is a table row, and a heading.
_ENTRY = re.compile(r"[ \t]*(?:(?:[-*+•]|\d+[.)])[ \t]|\|)")
_TITLE = re.compile(r"[ \t]*(?P<level>#{1,6})[ \t].*\s*")
# What a line that is only a name holds besides it: marks, and the number of a title.
_MARKS = re.compile(r"[\W_]*(?:\d+[.)][\W_]*)?")
# A label's own short form: "International Debt Statistics (IDS)".
_BRACKETED = re.compile(r"(?P<bare>.+?) \((?P<inside>[^()]+)\)")
_ACRONYM = re.compile(r"(?=(?:.*[A-Z]){2})[\w-]+")


class Operand(NamedTuple):
    """The magnitude of an amount a drawn calculation took in, the period it is of, and
    whether its unit is a percentage."""

    period: str
    value: float
    percent: bool = False


@dataclass(frozen=True)
class SourceFacts:
    """What the `sources` reads of one turn state, by dataset label. `unread` is what a
    documentation read shows of a dataset the catalogue does not list, whose dates are
    then missing. `operands` are the amounts the calculations its cards draw took in."""

    years: Mapping[str, frozenset[int]] = field(default_factory=dict)
    dates: Mapping[str, frozenset[Day]] = field(default_factory=dict)
    unread: tuple[str, ...] = ()
    operands: frozenset[Operand] = frozenset()


def _dates(text: str) -> Iterator[tuple[re.Match[str], Day]]:
    for match in _DATE.finditer(text):
        part = match.groupdict()
        if part["iso_year"]:
            day = part["iso_day"]
            yield match, (int(part["iso_year"]), int(part["iso_month"]), int(day) if day else None)
            continue
        month = _MONTHS.index((part["month"] or part["us_month"]).lower()) + 1
        day = part["day"] or part["us_day"]
        yield match, (int(part["year"] or part["us_year"]), month, int(day) if day else None)


def catalogue_years(catalogue: str) -> dict[str, frozenset[int]]:
    """The first and last year of each dataset the catalogue lists, empty for one
    listed with no years. Two datasets under one label give that label both."""
    years: dict[str, frozenset[int]] = {}
    for line in catalogue.splitlines():
        if entry := _CATALOGUE_LINE.match(line):
            ends = {int(year) for year in (entry["first"], entry["last"]) if year}
            years[entry["label"]] = years.get(entry["label"], frozenset()) | ends
    return years


def _refs(catalogue: str) -> dict[str, list[str]]:
    """The refs the catalogue lists under each label. A ref names itself too, since the
    documentation of a dataset with no title is headed by its ref."""
    refs: dict[str, list[str]] = {}
    for entry in filter(None, map(_CATALOGUE_LINE.match, catalogue.splitlines())):
        refs.setdefault(entry["label"], []).append(entry["ref"])
        refs.setdefault(entry["ref"], []).append(entry["ref"])
    return refs


def documented_dates(documentation: str) -> dict[str, frozenset[Day]]:
    """The dates one dataset's documentation states, under its heading's label."""
    heading = _HEADING.search(documentation)
    if heading is None:
        return {}
    return {heading["label"]: frozenset(day for _, day in _dates(documentation))}


def _sources_details(turn: Iterable[Mapping[str, Any]]) -> list[str]:
    """What each `sources` call that answered shows of its answer."""
    return [
        str(frame.get("detail") or "")
        for frame in turn
        if frame.get("event") == "activity.step"
        and frame.get("tool") == SOURCES
        and frame.get("status") == "complete"
    ]


async def _call(ref: str | None) -> str:
    async with Client(mcp) as client:
        answer = await client.call_tool(SOURCES, {} if ref is None else {"ref": ref})
    return "\n".join(block.text for block in answer.content if block.type == "text")


def _documented(detail: str) -> str | None:
    """The label a documentation read's detail opens with, alone or before the coverage;
    `None` for a catalogue read, which opens with its counts or lists several datasets."""
    label, coverage, _ = detail.partition(" \u00b7 Coverage:")
    listed = " \u00b7 " in label or label.startswith("DFO holds ")
    return label if coverage or not listed else None


type _Version = tuple[str, str]  # a dataset's id and its version's


class _Calculation(NamedTuple):
    """The version a card draws, those it was calculated from, and whether it summed them."""

    result: _Version
    inputs: frozenset[_Version]
    summed: bool


def _calculations(turn: Iterable[Mapping[str, Any]]) -> set[_Calculation]:
    """The calculations the cards of `turn` draw. A card that names no inputs draws none,
    and an input with no id names no version.
    The result is read from the frame's own provenance: the payload's may name a version
    that dfo-apis does not serve."""
    found: set[_Calculation] = set()
    for frame in turn:
        if frame.get("event") not in ("component.created", "component.revised"):
            continue
        description = frame.get("description") or {}
        inputs = [
            (one["id"], one["content_version"])
            for one in (description.get("cite") or {}).get("inputs") or ()
            if one["id"] is not None
        ]
        steps = {step["op"] for step in description.get("steps") or ()}
        if not inputs:
            continue
        drawn = frame["provenance"]["inputs"][0]
        found.add(
            _Calculation(
                result=(drawn["spec_id"], drawn["content_version"]),
                inputs=frozenset(inputs),
                summed="aggregate" in steps,
            )
        )
    return found


async def _version_facts(versions: Iterable[_Version]) -> list[dict[str, Any]]:
    async with Client(mcp):
        apis = record_lookup_client()
        assert apis is not None  # data-mcp installs it while it serves
        return [
            await apis.read_dataset_version(dataset_id=dataset, content_version=version)
            for dataset, version in versions
        ]


def _few_series(facts: Mapping[str, Any]) -> bool:
    return 0 < facts.get("series_total", len(facts.get("series") or ())) <= _MAX_OPERAND_SERIES


def share_operands(amounts: ShareAmounts) -> set[Operand]:
    """The two amounts of each share `amounts` states."""
    return {Operand(row.period, abs(value)) for row in amounts.rows for value in row.amounts or ()}


def input_operands(facts: Mapping[str, Any]) -> set[Operand]:
    """The amounts an input's `facts` state: the first rows, and each series' ends and
    extremes. A row is a percentage where every series is."""
    series = facts.get("series") or ()
    percent = [re.search(r"%|per\s?cent", str(one.get("unit")), re.I) is not None for one in series]
    points = [
        *(
            (one.get(end) or {}, of_percent)
            for one, of_percent in zip(series, percent, strict=True)
            for end in ("first", "latest", "highest", "lowest")
        ),
        *((row, bool(percent) and all(percent)) for row in facts.get("preview") or ()),
    ]
    return {
        Operand(point["period"], abs(float(point["value"])), of_percent)
        for point, of_percent in points
        if point.get("value") is not None and point.get("period") is not None
    }


async def _operands(calculation: _Calculation) -> set[Operand]:
    """The amounts `calculation` took in: of a sum, those of its shares alone. A version of
    more than `_MAX_OPERAND_SERIES` series gives none."""
    (result,) = await _version_facts([calculation.result])
    if (amounts := stated_amounts(result)) is not None:
        return share_operands(amounts) if _few_series(result) else set()
    if calculation.summed:
        return set()
    return {
        operand
        for facts in await _version_facts(sorted(calculation.inputs))
        if _few_series(facts)
        for operand in input_operands(facts)
    }


async def read_turn_facts(turn: Sequence[Mapping[str, Any]]) -> SourceFacts:
    """What the `sources` calls of `turn` answered and what the calculations its cards draw
    took in, read again from the dfo-apis at `DFO_APIS_URL`; empty for a turn with neither."""
    operands: set[Operand] = set()
    for calculation in _calculations(turn):
        operands |= await _operands(calculation)
    return replace(await _read_sources(turn), operands=frozenset(operands))


async def _read_sources(turn: Sequence[Mapping[str, Any]]) -> SourceFacts:
    """What the `sources` calls of `turn` answered. A detail names a dataset by its
    label, so the documentation of every dataset under that label is read."""
    details = _sources_details(turn)
    if not details:
        return SourceFacts()
    catalogue = await _call(None)
    refs = _refs(catalogue)
    labels = [label for label in map(_documented, details) if label is not None]
    dates: dict[str, frozenset[Day]] = {}
    for ref in dict.fromkeys(ref for label in labels for ref in refs.get(label, ())):
        for label, days in documented_dates(await _call(ref)).items():
            dates[label] = dates.get(label, frozenset()) | days
    unread = tuple(label for label in labels if label not in refs)
    return SourceFacts(years=catalogue_years(catalogue), dates=dates, unread=unread)


def _names(labels: Iterable[str]) -> dict[str, str]:
    """Each way a reply names a dataset, with its label: the label itself, and the label
    without its bracketed part or a bracketed acronym where only one dataset has it."""
    labels = set(labels)
    short: dict[str, set[str]] = {}
    for label in labels:
        if parts := _BRACKETED.fullmatch(label):
            short.setdefault(parts["bare"], set()).add(label)
            if _ACRONYM.fullmatch(parts["inside"]):
                short.setdefault(parts["inside"], set()).add(label)
    return {name: next(iter(of)) for name, of in short.items() if len(of) == 1} | {
        label: label for label in labels
    }


def _named(message: str, labels: Iterable[str]) -> list[tuple[int, int, str]]:
    """Where `message` names each dataset, the longest name where two overlap. A short
    name counts only as written, since in lower case it may be a common word."""
    found: list[tuple[int, int, str]] = []
    for name, label in sorted(_names(labels).items(), key=lambda pair: -len(pair[0])):
        flags = re.IGNORECASE if name == label else 0
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", message, flags):
            if not any(start < match.end() and match.start() < end for start, end, _ in found):
                found.append((match.start(), match.end(), label))
    return sorted(found)


def _blocks(message: str) -> Iterator[tuple[int, int, bool]]:
    """Where each block of `message` starts and ends, and whether it is an entry: a list
    item with what is indented under it, or a table row. Any other is a paragraph or a
    heading."""
    start = at = 0
    entry: int | None = None  # the indent of the entry the lines are in
    blank = False
    for line in message.splitlines(keepends=True):
        indent = len(line) - len(line.lstrip())
        opens = _ENTRY.match(line)
        outside = bool(line.strip()) and (entry is None or indent <= entry)
        if outside and (opens or blank or _TITLE.match(line)):
            yield start, at, entry is not None
            start, entry = at, indent if opens else None
        blank = not line.strip()
        at += len(line)
    yield start, at, entry is not None


def _stated_years(
    message: str, names: Sequence[tuple[int, int, str]], years: Mapping[str, frozenset[int]]
) -> Iterator[int]:
    """Where a block states the first or last year of a dataset it names. A heading, or a
    line that is only a name, names its dataset for the block after it, or for each entry
    of the list or table after it, and a heading for one below it in level too. A paragraph
    that ends in a colon names its datasets for the entries right after it."""
    unnamed = message
    for start, end, _ in names:
        unnamed = unnamed[:start] + " " * (end - start) + unnamed[end:]
    above: set[str] = set()  # the datasets the blocks before this one name for it
    level = 0  # the level of the heading `above` is from, 0 for no heading
    listing = False  # whether `above` is for list items and table rows alone
    for start, end, entry in _blocks(message):
        if listing and not entry:
            above = set()
        listing = entry
        own = {label for at, _, label in names if start <= at < end}
        labels = above | own
        ends = {year for label in labels for year in years.get(label, ())}
        for match in YEAR.finditer(message, start, end):
            if int(match.group()) in ends:
                yield match.start()
        if entry:
            continue
        if title := _TITLE.fullmatch(message, start, end):
            inner = 0 < level < len(title["level"])
            above, level = (labels if inner else own), len(title["level"])
            continue
        listing = message[start:end].rstrip("*_ \t\r\n").endswith(":")
        above = own if listing or _MARKS.fullmatch(unnamed, start, end) else set()
        level = 0


def quoted(message: str, facts: SourceFacts) -> set[int]:
    """The positions in `message` of the numbers that state a year of a dataset their
    block names, or a date of the dataset named last before them, or sit in a dataset's
    name written whole."""
    names = _named(message, [*facts.years, *facts.dates])
    positions = set(_stated_years(message, names, facts.years))
    for index, (start, end, label) in enumerate(names):
        positions |= {start + digits.start() for digits in re.finditer(r"\d+", message[start:end])}
        until = names[index + 1][0] if index + 1 < len(names) else len(message)
        for match, day in _dates(message[end:until]):
            if day in facts.dates.get(label, ()):
                positions |= {
                    end + match.start() + digits.start()
                    for digits in re.finditer(r"\d+", match.group())
                }
    return positions


def sentence_at(message: str, at: int) -> tuple[int, int]:
    """Where the sentence of `message` that holds `at` starts and ends."""
    ends = list(_SENTENCE_END.finditer(message))
    start = max((end.end() for end in ends if end.end() <= at), default=0)
    return start, min((end.start() for end in ends if end.start() > at), default=len(message))


def dated_years(message: str, start: int = 0, end: int | None = None) -> list[tuple[int, str]]:
    """Where `message` writes each year between `start` and `end`, those of a price base left
    out."""
    return [
        (match.start(), match.group())
        for match in YEAR.finditer(message, start, len(message) if end is None else end)
        if not PRICE_BASE_BEFORE.search(message, 0, match.start())
    ]


def beside_its_year(message: str, at: int, periods: Mapping[int, Iterable[str]]) -> bool:
    """Whether the amount of `message` at `at` is stated of a year of one of its periods.
    `periods` holds, by where it is written, each amount of the message and the periods it
    may be of.

    As many amounts as years, of no one year, pair in order: "from 2015 to 2022 it rose from
    62.3 to 63.5", "62.3 in 2015 and 63.5 in 2022". A sentence with no year pairs so with the
    last one before it that has any. Otherwise the year is the nearest before or after the
    amount in its sentence, or, in a sentence with none, any the message states."""
    held = {place: {y for one in of for y in YEAR.findall(one)} for place, of in periods.items()}
    start, end = sentence_at(message, at)
    amounts = [place for place in sorted(held) if start <= place < end]
    own = dated_years(message, start, end)
    years = own
    if not own and (earlier := dated_years(message, 0, start)):
        years = dated_years(message, sentence_at(message, earlier[-1][0])[0], start)
    if len(years) == len(amounts) > 1 and not set.intersection(*(held[one] for one in amounts)):
        return years[amounts.index(at)][1] in held[at]
    if own:
        before = [year for place, year in own if place < at][-1:]
        after = [year for place, year in own if place > at][:1]
        return not held[at].isdisjoint([*before, *after])
    return not held[at].isdisjoint(year for _, year in dated_years(message))


def _notes(turn: Iterable[Mapping[str, Any]]) -> str:
    """The notes the cards of `turn` carry."""
    return "\n".join(
        str(warning.get("detail") or "")
        for frame in turn
        if frame.get("event") in ("component.created", "component.revised")
        for warning in frame.get("warnings") or ()
    )


def _counts(text: str) -> dict[int, tuple[str, str]]:
    """Each count in `text`, by where it starts, with the word for what it counts."""
    return {
        match.start(): (match["count"].replace(",", ""), match["word"].lower())
        for match in _COUNT.finditer(text)
    }


def noted(message: str, turn: Iterable[Mapping[str, Any]]) -> set[int]:
    """The positions in `message`, the reply of `turn`, of the numbers a note on that
    turn's cards states: a year of 1900 to 2099, wherever the reply writes it, or a count
    of the same thing ("46 private donors")."""
    notes = _notes(turn)
    years = {year for year in YEAR.findall(notes) if year.startswith(("19", "20"))}
    counts = set(_counts(notes).values())
    return {match.start() for match in YEAR.finditer(message) if match.group() in years} | {
        start for start, count in _counts(message).items() if count in counts
    }
