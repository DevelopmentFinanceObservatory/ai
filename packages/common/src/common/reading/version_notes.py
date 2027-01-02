"""What a reader of a `/v2` version is told of it, whichever tool read it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from common.reading.figures import SeriesPoint, UnitReading, series_summary
from common.reading.lists import joined
from common.reading.share_amounts import ShareAmounts, stated_unit

type Points = tuple[SeriesPoint, SeriesPoint, SeriesPoint, SeriesPoint]

_NO_UNIT = UnitReading(kind="none", label="")


def version_heading(facts: Mapping[str, Any]) -> list[str]:
    """The sentence is first because a step's lead and a cut digest keep only the first line, and
    two versions can share a title. A version can state neither.
    """
    title, sentence = (
        text if isinstance(text := facts.get(name), str) else "" for name in ("title", "sentence")
    )
    if not title or title == sentence.removesuffix("."):
        return [sentence] if sentence else []
    return [sentence, f"Title: {title}"] if sentence else [title]


def citation_note(facts: Mapping[str, Any]) -> str | None:
    cited = facts.get("cite_as")
    return f"Cite this result as {cited}" if isinstance(cited, str) else None


def unstated_side_note(
    word: str, *, does: Literal["covers", "adds up"] = "covers", one_side: bool = False
) -> str:
    """For a side of a flow whose members the dataset does not name."""
    named, figures = (
        ("One side of the calculation", "that side") if one_side else ("The dataset", "each figure")
    )
    return f"{named} names no {word}, so {figures} {does} every {word} in the data."


def moved_note(datasets: Sequence[str] = ()) -> str:
    """`datasets` are the ids to read again, where the caller can."""
    note = (
        "The data behind this result changed after it was retrieved. The result uses the newer "
        "data, so it can differ from figures, dates and years stated from the retrieval."
    )
    if not datasets:
        return note
    return (
        f"{note} Tell the user the data was updated, and read {joined(datasets)} again before "
        "setting its figures beside this result."
    )


def listed_series(facts: Mapping[str, Any], *, cap: int) -> list[tuple[Mapping[str, Any], Points]]:
    """Empty when the version has more than `cap` series, or one's points are not stated."""
    series = facts.get("series")
    if not isinstance(series, list) or not 0 < len(series) <= cap:
        return []
    if facts.get("series_total") != len(series):
        return []
    listed = []
    for entry in series:
        points = _points(entry) if isinstance(entry, Mapping) else None
        if points is None:
            return []
        listed.append((entry, points))
    return listed


def _points(entry: Mapping[str, Any]) -> Points | None:
    points = []
    for key in ("first", "latest", "lowest", "highest"):
        point = entry.get(key)
        if not isinstance(point, Mapping):
            return None
        period, value = point.get("period"), point.get("value")
        if not isinstance(period, str) or type(value) not in (int, float):
            return None
        points.append(SeriesPoint(period, float(value)))
    first, latest, lowest, highest = points
    return first, latest, lowest, highest


def series_lines(
    facts: Mapping[str, Any],
    *,
    cap: int,
    unit: UnitReading | None = None,
    relative: bool = True,
    names_one: bool = True,
    amounts: ShareAmounts | None = None,
) -> list[str]:
    """`unit` is how the rows' one unit prints, read from the facts when not given. Each of several
    units is stated by its label alone. `amounts` adds the two amounts behind a share's first and latest value.
    """
    listed = listed_series(facts, cap=cap)
    several = len({entry.get("unit") for entry, _ in listed}) > 1
    if unit is None and not several:
        unit = stated_unit(facts.get("unit"))
    lines = []
    for entry, (first, latest, lowest, highest) in listed:
        stated = entry.get("unit")
        named = [entry.get("label"), stated if several else None]
        if len(listed) == 1 and not names_one:
            named = []
        reading = UnitReading(kind="other", label=stated) if isinstance(stated, str) else _NO_UNIT
        line = series_summary(
            first=first,
            latest=latest,
            lowest=lowest,
            highest=highest,
            unit=reading if several or unit is None else unit,
            label=", ".join(text for text in named if isinstance(text, str) and text) or None,
            relative=relative,
        )
        lines.append(line + _ends_amounts(first, latest, amounts=amounts))
    return lines


def _ends_amounts(first: SeriesPoint, latest: SeriesPoint, *, amounts: ShareAmounts | None) -> str:
    if amounts is None:
        return ""
    ends = {point.period: point.value for point in (first, latest)}
    texts = [
        f"{amounts.text(pair)} ({period})"
        for period, value in ends.items()
        if (pair := amounts.at(period, value)) is not None
    ]
    return f"; {', '.join(texts)}" if texts else ""
