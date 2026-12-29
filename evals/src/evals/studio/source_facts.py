"""The years, counts and dates a reply may quote from a dataset's own record.

The stream shows a `sources` read as one line cut to a fixed length
(`harness.studio.translate.details.sources_detail`), and leaves out the dates a dataset's
documentation states, so a reply can quote a true year that no frame carries. A
live run therefore reads the same text again, through the tool the agent called
(`read_turn_facts`), and only for a turn that called it. `quoted` then says
which numbers of the reply are facts of the dataset it was naming:

- a year is the first or last of that dataset's own range in the catalogue, in the
  paragraph or list item that names it;
- a date is one that dataset's documentation states, read in that turn, and
  matches whole: a right year with a wrong day grounds nothing.

`noted` does the same for the note a card carries (`warnings`): a year the note
states, or a count followed by the word that follows it there.

Each answers with positions in the message, so a number that is true of one
dataset grounds nowhere else.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from data_mcp.server import mcp
from fastmcp import Client

SOURCES = "sources"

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

_YEAR = re.compile(r"(?<![\d.,$€£-])(?:19|20)\d{2}(?![\d%]|[.,]\d)")
_COUNT = re.compile(r"(?<![\d.,$€£])(?P<count>\d[\d,]*)\s+(?P<word>[a-z]+)", re.IGNORECASE)
_BLOCK_END = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class SourceFacts:
    """What the `sources` reads of one turn state, by dataset label."""

    years: Mapping[str, frozenset[int]] = field(default_factory=dict)
    dates: Mapping[str, frozenset[Day]] = field(default_factory=dict)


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


def _refs(catalogue: str) -> dict[str, str]:
    entries = filter(None, map(_CATALOGUE_LINE.match, catalogue.splitlines()))
    return {entry["label"]: entry["ref"] for entry in entries}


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


async def read_turn_facts(turn: Sequence[Mapping[str, Any]]) -> SourceFacts:
    """What the `sources` calls of `turn` answered, read again from the dfo-apis
    at `DFO_APIS_URL`; empty for a turn that made none. A documentation read
    opens its detail with the dataset's label alone, where a catalogue read's
    first fact is its counts or a dataset with its years."""
    details = _sources_details(turn)
    if not details:
        return SourceFacts()
    catalogue = await _call(None)
    refs = _refs(catalogue)
    dates: dict[str, frozenset[Day]] = {}
    for detail in details:
        label, _, rest = detail.partition(" \u00b7 ")
        if label in refs and (not rest or rest.startswith("Coverage:")):
            dates |= documented_dates(await _call(refs[label]))
    return SourceFacts(years=catalogue_years(catalogue), dates=dates)


def _named(message: str, labels: Iterable[str]) -> list[tuple[int, int, str]]:
    """Where `message` names each label, the longest where two overlap."""
    found: list[tuple[int, int, str]] = []
    for label in sorted(set(labels), key=len, reverse=True):
        for match in re.finditer(rf"(?<!\w){re.escape(label)}(?!\w)", message, re.IGNORECASE):
            if not any(start < match.end() and match.start() < end for start, end, _ in found):
                found.append((match.start(), match.end(), label))
    return sorted(found)


def quoted(message: str, facts: SourceFacts) -> set[int]:
    """The positions in `message` of the numbers that state a year or a date of
    the dataset named last before them, or sit in a dataset's name written whole."""
    names = _named(message, [*facts.years, *facts.dates])
    positions: set[int] = set()
    for index, (start, end, label) in enumerate(names):
        positions |= {start + digits.start() for digits in re.finditer(r"\d+", message[start:end])}
        until = names[index + 1][0] if index + 1 < len(names) else len(message)
        block = _BLOCK_END.search(message, end, until)
        positions |= {
            match.start()
            for match in _YEAR.finditer(message, end, block.start() if block else until)
            if int(match.group()) in facts.years.get(label, ())
        }
        for match, day in _dates(message[end:until]):
            if day in facts.dates.get(label, ()):
                positions |= {
                    end + match.start() + digits.start()
                    for digits in re.finditer(r"\d+", match.group())
                }
    return positions


def _notes(turn: Iterable[Mapping[str, Any]]) -> str:
    """The notes the cards of `turn` carry."""
    return "\n".join(
        str(warning.get("detail") or "")
        for frame in turn
        if frame.get("event") in ("component.created", "component.revised")
        for warning in frame.get("warnings") or ()
    )


def noted(message: str, turn: Iterable[Mapping[str, Any]]) -> set[int]:
    """The positions in `message` of the numbers a card's note states: a year, or
    a count of the same thing ("46 private donors")."""
    notes = _notes(turn)
    years = set(_YEAR.findall(notes))
    counts = {(match["count"], match["word"].lower()) for match in _COUNT.finditer(notes)}
    return {match.start() for match in _YEAR.finditer(message) if match.group() in years} | {
        match.start()
        for match in _COUNT.finditer(message)
        if (match["count"], match["word"].lower()) in counts
    }
