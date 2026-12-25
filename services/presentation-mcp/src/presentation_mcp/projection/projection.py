"""The text projection: a resolved revision as a few lines a model reads.

A write_component or describe_component result leads its `content` with this, where
`tools._projection` calls for it. It is built from the envelope alone. The first line
names the component's kind and what it shows (`drawn_text`), stamped with the
component id and revision (`common.mcp.component_pin.component_pin`). The summary
follows (`summary_lines`): per series its first, latest, lowest and highest values and
its change, through `common.reading.figures`; for a bar of one period its largest and
smallest bars; for a stat card its value and change; for a table its size, its unit
and the frame `download_data` takes for its rows. Money figures name their price basis
and base year (`_unit_words`). A data freshness note follows only when the data ends
before the drawn window or holds partial periods, then the card's caveats and its
citation. No table of values reaches the model.

The projection is bounded whatever the payload: more than `SERIES_LINE_CAP` series
print as a count with the highest and lowest latest values, and the whole text is cut
at `MAX_PROJECTION_BYTES`.

A revise that leaves the visible data as it was gets `delta_projection`, one line
naming what the patch changed (`values_unchanged`).

`app_view` reuses `describe`, `title_text` and the `*_text` helpers, so the text and
interactive views word labels, sources, and warnings alike.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from common.mcp.component_pin import component_pin
from common.mcp.frame_line import frame_line
from common.reading.figures import (
    SERIES_LINE_CAP,
    SeriesPoint,
    UnitReading,
    printed,
    printed_operands,
    series_summary,
    unit_reading,
)
from common.reading.periods import span_words, states_span
from common.reading.role_nouns import MEMBER_NOUNS, role_nouns
from dfo_spec_kit.units import UnpricedMoney, parse_unit

from presentation_mcp.projection.card_facts import (
    RELATIVE_CHANGE_UNIT,
    CardFacts,
    Source,
    card_facts,
    difference_reading,
    model_caveats,
    one_line,
    value_reading,
)

# The longest series label, dimension, field name or changed value a projection writes whole.
MAX_LABEL_CHARS = 32
MAX_TEXT_CHARS = 120
MAX_NAMED_ENTITIES = 3
MAX_SOURCES = 5
MAX_URL_CHARS = 300
# A narration is its text, so the projection keeps all of it. The catalogue
# caps it at 2,000 characters.
MAX_NOTE_CHARS = 2000
MAX_PROJECTION_BYTES = 12 * 1024
# What closes a projection cut at `MAX_PROJECTION_BYTES`.
PROJECTION_CUT_NOTICE = "The rest of this summary is left out for length."
# The label of a reading in percentage points (`_unit_of`).
POINTS = "percentage points"

# The words naming each member type a server draws.
KIND_WORDS: Mapping[str, str] = {
    "line_chart": "Line chart",
    "bar_chart": "Bar chart",
    "table": "Table",
    "stat_card": "Stat card",
    "note_narration": "Narration",
    "source_card": "Source card",
}

# Per member type, the intent fields that change how a component looks and none of
# the facts it shows: `title` on every member that has one, and `scale` and `range` on
# the value axis of line_chart and bar_chart. A revise that changed only these leaves
# the values as they were (`values_unchanged`). A revise that changed any other field,
# or any field of a member type this map does not name, may have changed them.
_PRESENTATION_ONLY_FIELDS: Mapping[str, frozenset[str]] = {
    "line_chart": frozenset({"title", "scale", "range"}),
    "bar_chart": frozenset({"title", "scale", "range"}),
    "table": frozenset({"title"}),
    "stat_card": frozenset({"title"}),
    "note_narration": frozenset(),
    "source_card": frozenset(),
}

_MARKDOWN_ACTIVE = re.compile(r"([\\`*_\[\]<>|~#])")
_HTTPS_URL = re.compile(r"https://[^\s<>]+")


def text_projection(envelope: Mapping[str, Any]) -> str:
    """The envelope as a stamped first line and its summary.

    Args:
        envelope: The resolved revision,
            `{schema_version, catalog_version, component_id, revision, provenance, component}`, with
            a `description` on a described card.

    Returns:
        At most `MAX_PROJECTION_BYTES` of UTF-8 text, such as "Line chart (`cmp_1`,
        revision 1), showing GDP growth in Kenya, 2015 to 2022." and the summary lines.
    """
    component = envelope["component"]
    stamp = component_pin(component_id=envelope["component_id"], revision=envelope["revision"])
    kind = kind_text(component)
    if component["type"] in _DRAWN_TYPES:
        lead = f"{kind} ({stamp}), showing {drawn_text(envelope)}."
    else:
        lead = f"{kind} ({stamp})."
    return _bounded("\n".join([lead, *summary_lines(envelope)]))


def delta_projection(envelope: Mapping[str, Any], changed: Sequence[Mapping[str, Any]]) -> str:
    """A revise that left the visible data unchanged, as one stamped line.

    Args:
        envelope: The resolved revision the revise minted.
        changed: The write reply's `changed` entries, `{"field", "prior", "new"}`,
            or `{"field"}` alone where the value is not disclosed.

    Returns:
        The changes, e.g. "scale linear to log, values unchanged
        (`cmp_1`, revision 3)."
    """
    stamp = component_pin(component_id=envelope["component_id"], revision=envelope["revision"])
    return f"{delta_text(changed)} ({stamp})."


def delta_text(changed: Sequence[Mapping[str, Any]]) -> str:
    """What a revise's `changed` entries changed, e.g. "scale linear to log, values
    unchanged", or "Nothing changed" for none."""
    if not changed:
        return "Nothing changed"
    changes = "; ".join(_md(_change_text(entry)) for entry in changed)
    return f"{changes}, values unchanged"


def values_unchanged(component_type: str, changed: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a revise of a `component_type` whose reply names `changed` left every
    value as it was: each changed field is one that changes only how the component
    looks (`_PRESENTATION_ONLY_FIELDS`)."""
    presentation_only = _PRESENTATION_ONLY_FIELDS.get(component_type)
    touched = {entry.get("field") for entry in changed}
    return presentation_only is not None and touched <= presentation_only


def kind_text(component: Mapping[str, Any]) -> str:
    """The words naming the component's member type, such as "Line chart"."""
    return KIND_WORDS.get(str(component.get("type")), "Component")


def drawn_text(envelope: Mapping[str, Any]) -> str:
    """What the component shows, for a sentence's "showing ...".

    A described card reads its description's title, with a lowercase first word
    unless that word starts a name the card shows or is an acronym ("net
    disbursements to Kenya ... in 2024", "GDP growth in Kenya, 2015 to 2022"). A title
    ending in its one drawn period reads "in" that period. A card whose steps keep the
    top or bottom N of a ranking it draws whole adds "from the top 10 providers". A
    card with no description is described from its structured fields, naming up to
    `MAX_NAMED_ENTITIES` entities and counting more.
    """
    component = envelope["component"]
    description = envelope.get("description")
    if not isinstance(description, Mapping):
        return _subject(envelope)
    title = description.get("title")
    if not isinstance(title, str) or not title.strip():
        return _subject(envelope)
    text = one_line(title)
    period = (((description.get("about") or {}).get("drawn") or {}).get("period")) or {}
    start, end = period.get("start"), period.get("end")
    if start and start == end and text.endswith(f", {start}"):
        text = f"{text.removesuffix(f', {start}')} in {start}"
    text = _md(_sentence_case(text, names=_named_labels(component, description)))
    ranking = _ranking_clause(description, drawn=len(component.get("series") or ()))
    return f"{text} {ranking}" if ranking else text


def summary_lines(envelope: Mapping[str, Any]) -> list[str]:
    """The summary under a component's first line: its values (`_SUMMARIES`), a note
    when the data ends before the drawn window or holds partial periods
    (`freshness_note`), every caveat a model reads (`card_facts.model_caveats`) as
    `warning_texts` writes it, whole, and its citation."""
    component = envelope["component"]
    facts = card_facts(envelope)
    body = _SUMMARIES.get(component["type"])
    lines = [] if body is None else body(envelope, facts)
    if (freshness := freshness_note(envelope, facts)) is not None:
        lines.append(freshness)
    shown = dataclasses.replace(facts, caveats=model_caveats(facts))
    lines.extend(_md(one_line(text)) for text in warning_texts(shown))
    if facts.citation is not None:
        lines.append(f"Source: {_md(_sentence(one_line(facts.citation)))}")
    return lines


def freshness_note(envelope: Mapping[str, Any], facts: CardFacts) -> str | None:
    """The note "Data through P." when the card's data ends at a period P before the end of the
    window it draws, and the partial periods it marks, else `None`."""
    freshness = facts.freshness
    if freshness is None:
        return None
    parts = []
    through, end = freshness.data_through, _drawn_end(envelope)
    if through and end and str(through) < str(end):
        parts.append(f"Data through {through}")
    if freshness.partial_marks:
        parts.extend(freshness.partial_marks)
    elif freshness.partial_period:
        parts.append("the card includes partial data")
    if not parts:
        return None
    text = "; ".join(parts)
    return _md(text[0].upper() + text[1:] + ".")


def describe(component: Mapping[str, Any]) -> str:
    """The component's one-line description, derived from its structured fields.

    It names the component type, what is measured, the entities or
    categories shown, and the period covered. The model-authored title never
    stands in for it.
    """
    kind = component["type"]
    match kind:
        case "line_chart":
            window = component["x_axis"]["window"]
            text = (
                f"Line chart of {_clip(component['y_axis']['label'], MAX_TEXT_CHARS)} for "
                f"{_entities(component['series'])}, {_span([window['start'], window['end']])}"
            )
        case "bar_chart":
            axis = component["category_axis"]
            by = (
                f" by {_clip(axis['category_dimension'], MAX_LABEL_CHARS)}"
                if axis["mode"] == "entity"
                else ""
            )
            span = (
                axis["period"]
                if axis["mode"] == "entity"
                else _span([axis["window"]["start"], axis["window"]["end"]])
            )
            text = (
                f"Bar chart of {_clip(component['value_axis']['label'], MAX_TEXT_CHARS)}{by} "
                f"for {_entities(component['series'])}, {span}"
            )
        case "table":
            rows = component["rows"]
            dimensions = [_clip(label, MAX_LABEL_CHARS) for label in _row_labels(component)]
            by = f" by {_named(dimensions)}"
            text = f"Table of {len(rows):,} rows{by}, {_span(sorted({r['period'] for r in rows}))}"
        case "stat_card":
            text = (
                f"Stat card of {_clip(component['label'], MAX_TEXT_CHARS)}, {component['period']}"
            )
        case "note_narration":
            text = "Narration in the model's voice"
        case "source_card":
            count = len(component["source_refs"])
            text = f"Source card listing {count} source{'' if count == 1 else 's'}"
        case _:
            text = f"A {kind} component, a type this server does not draw"
    return text


def title_text(component: Mapping[str, Any]) -> str | None:
    """The model-authored title, clipped, or `None` for a member without one
    and for a type this server does not draw."""
    if component["type"] not in KIND_WORDS:
        return None
    title = component.get("title")
    return None if title is None else _clip(title["text"], MAX_TEXT_CHARS)


def sources_for(facts: CardFacts, refs: Sequence[str] | None = None) -> list[Source]:
    """The card's sources, in order, restricted to `refs` when given."""
    if refs is None:
        return list(facts.sources)
    by_key = {source.key: source for source in facts.sources}
    return [by_key[ref] for ref in refs if ref in by_key]


def source_url(source: Source) -> str | None:
    """A source's URL where it is https and short enough to show whole."""
    url = source.url
    if url is None or len(url) > MAX_URL_CHARS or _HTTPS_URL.fullmatch(url) is None:
        return None
    return url


def freshness_text(facts: CardFacts) -> str | None:
    """The freshness line the app view shows, or `None` when the card states none."""
    freshness = facts.freshness
    if freshness is None:
        return None
    parts = []
    if freshness.data_through:
        parts.append(f"Data through {freshness.data_through}")
    if freshness.partial_marks:
        parts.extend(freshness.partial_marks)
    elif freshness.partial_period:
        parts.append("the card includes partial data")
    if freshness.last_refreshed:
        parts.append(f"last refreshed {freshness.last_refreshed}")
    if freshness.newer_download:
        parts.append(f"a newer source download on {freshness.newer_download} is not in this card")
    if freshness.next_expected:
        parts.append(f"next update expected {freshness.next_expected}")
    if not parts:
        return None
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def warning_texts(facts: CardFacts) -> list[str]:
    """Every warning of `facts`, whole: the sentence alone, since its `kind` is an
    internal name and the sentence says what it covers."""
    return [warning.detail for warning in facts.caveats]


def citation_text(facts: CardFacts) -> str | None:
    """The citation, clipped, or `None` for a card that cites nothing."""
    return None if facts.citation is None else _clip(facts.citation, MAX_TEXT_CHARS)


# --- summaries ----------------------------------------------------------------

type _Summary = Callable[[Mapping[str, Any], CardFacts], list[str]]


def _series_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """One `series_summary` line per series with a value, or past `SERIES_LINE_CAP`
    the count and the highest and lowest latest values. The words its figures leave
    out follow the lines (`_unit_closed`)."""
    series = [one for one in envelope["component"]["series"] if _valued(one["points"])]
    if len(series) > SERIES_LINE_CAP:
        return _over_cap_lines(envelope, series, facts, latest=True)
    units = [_unit_of(envelope, one.get("unit"), facts) for one in series]
    lines = []
    for one, unit in zip(series, units, strict=True):
        points = _valued(one["points"])
        lines.append(
            series_summary(
                first=points[0],
                latest=points[-1],
                lowest=min(points, key=lambda point: point.value),
                highest=max(points, key=lambda point: point.value),
                unit=unit,
                label=_md(one_line(one["label"])),
            )
        )
    return _unit_closed(lines, units)


def _over_cap_lines(
    envelope: Mapping[str, Any],
    series: Sequence[Mapping[str, Any]],
    facts: CardFacts,
    *,
    latest: bool,
) -> list[str]:
    """A count past `SERIES_LINE_CAP`, such as "14 providers. Highest latest value: X,
    US$1.2 billion. Lowest: Y, US$3 million.", and the words its figures leave out
    (`_unit_closed`). `latest` compares each series' latest value; a bar's one value
    otherwise ("Highest value"). Series in more than one unit compare only within a
    unit, so the line names the units in place of extremes."""
    _, plural = _member_nouns(envelope)
    units = {_unit_of(envelope, one.get("unit"), facts) for one in series}
    if len(units) > 1:
        names = sorted(_md(unit.label or "plain numbers") for unit in units)
        return [f"{len(series):,} {plural}, in {len(units)} units: {_and(names)}."]
    unit = units.pop()
    values = [(one, _valued(one["points"])[-1].value) for one in series]
    high = max(values, key=lambda pair: pair[1])
    low = min(values, key=lambda pair: pair[1])
    high_text, low_text = (
        one.text for one in printed_operands([high[1], low[1]], unit=unit).operands
    )
    which = "Highest latest value" if latest else "Highest value"
    line = (
        f"{len(series):,} {plural}. {which}: {_md(one_line(high[0]['label']))}, "
        f"{high_text}. Lowest: {_md(one_line(low[0]['label']))}, {low_text}"
    )
    return _unit_closed([line], [unit])


def _bar_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """A bar of one period: each bar's value, largest first, one line each, or past
    `SERIES_LINE_CAP` the count and the largest and smallest. Bars in one unit print
    together as one set of operands (`printed_operands`); a bar in another unit than
    the rest prints in its own set. The words the figures leave out follow the lines
    (`_unit_closed`). A bar over periods reads as a line chart does
    (`_series_summary`)."""
    component = envelope["component"]
    if component["category_axis"]["mode"] != "entity":
        return _series_summary(envelope, facts)
    bars = [
        (one, points[0].value) for one in component["series"] if (points := _valued(one["points"]))
    ]
    if len(bars) > SERIES_LINE_CAP:
        return _over_cap_lines(envelope, [one for one, _ in bars], facts, latest=False)
    bars.sort(key=lambda pair: pair[1], reverse=True)
    units = [_unit_of(envelope, one.get("unit"), facts) for one, _ in bars]
    texts: dict[int, str] = {}
    for unit in set(units):
        indices = [i for i, other in enumerate(units) if other == unit]
        shown = printed_operands([bars[i][1] for i in indices], unit=unit).operands
        texts |= {i: one.text for i, one in zip(indices, shown, strict=True)}
    lines = [f"{_md(one_line(one['label']))}: {texts[i]}" for i, (one, _) in enumerate(bars)]
    return _unit_closed(lines, units)


def _row_labels(component: Mapping[str, Any]) -> list[str]:
    """What a table's rows are by: the label of each dimension column whose value
    differs between rows, else "period", since a table with one value in every
    dimension column has one row per period. A column constant across the rows
    names the table's subject, not its rows, and its label may be an internal name."""
    rows = component["rows"]
    labels = [
        column["label"]
        for column in component["columns"]
        if column["key"] not in ("period", "value")
        and len({str((row.get("dimensions") or {}).get(column["key"])) for row in rows}) > 1
    ]
    return labels or ["period"]


def _table_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """What the table holds, and where its values are.

    A described card's size, such as "Table of 42 rows by country, 2010 to 2023." (an
    undescribed card's first line says it, `_subject`), then the unit its values are
    in (`_table_units`), then the frame `download_data` takes for the values
    (`_export_lines`). The projection prints none of the rows."""
    component = envelope["component"]
    rows = component["rows"]
    lines = []
    if envelope.get("description") is not None:
        by = f" by {_and([one_line(label) for label in _row_labels(component)])}"
        periods = sorted({str(row["period"]) for row in rows})
        span = span_words(periods[0], periods[-1]) if periods else ""
        lines.append(_md(f"Table of {len(rows):,} rows{by}{f', {span}' if span else ''}."))
    units = {_unit_of(envelope, row.get("unit"), facts) for row in rows}
    lines.extend(_table_units(units))
    lines.extend(_export_lines(envelope))
    return lines


def _table_units(units: set[UnitReading]) -> list[str]:
    """The unit a table's values are in, by its whole label, since the table prints
    no figure to carry a sign: "Values are in constant 2020 prices, US dollars.", or
    each unit's label for a table in several, counted as listed. Rows with no unit
    are named as such."""
    labels = sorted({unit.label for unit in units if unit.label})
    if not labels:
        return []
    unlabelled = any(not unit.label for unit in units)
    if len(labels) == 1:
        text = f"Values are in {labels[0]}"
        return [_md(f"{text}; some rows carry no unit." if unlabelled else f"{text}.")]
    text = f"Values are in {len(labels)} units: {_and(labels)}"
    return [_md(f"{text}; some rows carry no unit." if unlabelled else f"{text}.")]


def _export_lines(envelope: Mapping[str, Any]) -> list[str]:
    """Where a table's values are: `download_data` with the frame the card draws as
    `frame_ref`, each input frame on a `frame_line`. Only a dataset frame, a whole
    `spec_` id and `content_version` pair, counts: `download_data` holds no file of a
    computed (`ops_`) frame. A card whose provenance names no such pair points
    nowhere."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or ()
    frames = [
        frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"])
        for frame in inputs
        if isinstance(frame, Mapping)
        and isinstance(frame.get("spec_id"), str)
        and frame["spec_id"].startswith("spec_")
        and isinstance(frame.get("content_version"), str)
    ]
    if not frames:
        return []
    which = "this frame" if len(frames) == 1 else "one of these frames"
    return [f"For the values, call download_data with {which} as frame_ref.", *frames]


def _stat_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """A stat card's value and change, such as "Value: US$845.5 million in 2024, change
    +12.3% from 2023."""
    component = envelope["component"]
    unit = _unit_of(envelope, component.get("unit"), facts)
    value = _with_points(printed(component["value"], unit=unit).text, unit)
    text = f"Value: {value} in {component['period']}"
    change = component.get("change")
    if change is not None:
        start = change["basis"][0]
        stated = _stated_change(change, component.get("unit"), reading=unit)
        text = f"{text}, change {stated} from {start}"
    return [f"{text}."]


def _stated_change(change: Mapping[str, Any], unit: Any, *, reading: UnitReading) -> str:
    """A stat card's change as a figure: a `percent_change` as a signed per cent, a
    `difference` of a per-cent kind in percentage points, any other difference in the
    value's `reading`.

    The card holds the change and its latest value, not its start, so the change
    prints alone at its own three figures (`printed`) and is not derived from the
    value line beside it."""
    if change["derivation"] == "percent_change":
        return printed(change["value"], unit=unit_reading("Percent")).signed
    difference = difference_reading(unit)
    if difference.kind != "plain":
        points = printed(difference.scaled(change["value"]), unit=unit_reading(None)).signed
        return f"{points} percentage points"
    return printed(change["value"], unit=reading).signed


def _note_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """The narration's text, labelled as the model's."""
    del facts
    text = _clip(envelope["component"]["text"], MAX_NOTE_CHARS)
    return [f"Model narration: {_md(text)}"]


def _source_summary(envelope: Mapping[str, Any], facts: CardFacts) -> list[str]:
    """One bullet per listed source: name, licence, retrieval date, and link,
    each but the name where the card states it."""
    sources = sources_for(facts, envelope["component"]["source_refs"])
    lines = []
    for source in sources:
        parts = [_md(_clip(source.name, MAX_TEXT_CHARS))]
        if source.licence:
            parts.append(f"licence {_md(_clip(source.licence, MAX_TEXT_CHARS))}")
        if source.retrieved:
            parts.append(f"retrieved {source.retrieved}")
        url = source_url(source)
        link = f": <{url}>" if url else ""
        lines.append(f"- {', '.join(parts)}{link}")
    return lines


_SUMMARIES: Mapping[str, _Summary] = {
    "line_chart": _series_summary,
    "bar_chart": _bar_summary,
    "table": _table_summary,
    "stat_card": _stat_summary,
    "note_narration": _note_summary,
    "source_card": _source_summary,
}
# The types that draw data, whose first line says what they show (`drawn_text`).
_DRAWN_TYPES = frozenset({"line_chart", "bar_chart", "table", "stat_card"})


# --- helpers ------------------------------------------------------------------


def _valued(points: Sequence[Mapping[str, Any]]) -> list[SeriesPoint]:
    """The points that carry a value, in period order."""
    valued = [
        SeriesPoint(period=str(point["period"]), value=float(point["value"]))
        for point in points
        if isinstance(point.get("value"), int | float)
    ]
    return sorted(valued, key=lambda point: point.period)


def _with_points(text: str, unit: UnitReading) -> str:
    """One printed figure with the words it leaves out (`_unit_words`) beside it: a
    noun after the figure ("3.34 US dollars per Total population"), a price basis in
    brackets ("US$441.9 million (constant 2020 prices, US dollars)")."""
    words = _unit_words(unit)
    if words is None:
        return text
    return f"{text} ({words})" if unit.kind == "money" else f"{text} {words}"


def _unit_closed(lines: Sequence[str], units: Sequence[UnitReading]) -> list[str]:
    """Figure lines, one per unit in `units`, with the words their figures leave out
    (`_unit_words`): named once after the lines, "Values are in constant 2020 prices,
    US dollars.", when every line shares them, else at the end of each line that has
    them, so no line reads as bare numbers beside one in another unit."""
    words = [_unit_words(unit) for unit in units]
    if len(set(words)) == 1:
        closed = [f"{line}." for line in lines]
        return [*closed, _md(f"Values are in {words[0]}.")] if words[0] else closed
    return [
        f"{line}; in {_md(said)}." if said else f"{line}."
        for line, said in zip(lines, words, strict=True)
    ]


def _unit_words(unit: UnitReading) -> str | None:
    """The words of a unit its printed figures leave out: the label of one whose
    figures print no sign or noun (kind `other` or `none`), such as "percentage points"
    or "US dollars per Total population", and the price basis of money that states
    one, such as "constant 2020 prices, US dollars". Money whose label is its currency
    alone, and every other unit, prints all it says: `None`."""
    if unit.kind in ("other", "none"):
        return unit.label or None
    if unit.kind == "money" and unit.label != unit.currency_noun:
        return unit.label
    return None


def _unit_of(envelope: Mapping[str, Any], unit: Any, facts: CardFacts) -> UnitReading:
    """How a value in `unit` on this card reads.

    A card whose values are a difference of per-cent values (`CardFacts.points_of`)
    reads them as plain numbers of percentage points, labelled `POINTS`. A structured
    unit reads by itself, since it carries the magnitude its values are stored in, and
    so does `RELATIVE_CHANGE_UNIT`. A text unit, which is a label, reads by the unit
    ref the card's description states, else as its own label. A card with neither
    reads plain numbers.
    """
    if facts.points_of is not None and unit == facts.points_of:
        places = value_reading(unit, facts.points_of).places
        return UnitReading(kind="none", label=POINTS, scale=10.0**places)
    if isinstance(unit, Mapping):
        return unit_reading(unit)
    if unit == RELATIVE_CHANGE_UNIT:
        return unit_reading(RELATIVE_CHANGE_UNIT)
    description = envelope.get("description")
    stated = ((description or {}).get("about") or {}).get("unit")
    if isinstance(stated, Mapping) and isinstance(stated.get("ref"), str):
        return _described_unit(stated)
    if isinstance(unit, str):
        return unit_reading(unit, label=one_line(unit))
    return unit_reading(None)


def _described_unit(stated: Mapping[str, Any]) -> UnitReading:
    """The reading of the unit a card's description states: its ref, with the price
    basis and base year stated beside a currency ref that holds none of its own, so
    `CurrencyUSD` stated at constant 2020 prices reads "constant 2020 prices, US
    dollars"."""
    ref = stated["ref"]
    reading = unit_reading(ref, label=stated.get("label"))
    prices = stated.get("prices")
    if prices not in ("current", "constant"):
        return reading
    match parse_unit(ref.removeprefix("dcid:")):
        case UnpricedMoney(currency=currency):
            return unit_reading(
                {
                    "currency": currency,
                    "prices": prices,
                    "base_year": stated.get("base_year"),
                    "deflation_basis": stated.get("deflation_basis"),
                }
            )
    return reading


def _member_nouns(envelope: Mapping[str, Any]) -> tuple[str, str]:
    """The nouns for what a chart's series are: the role of the dimension its
    description draws, or its category dimension, as `role_nouns` names it; a role it
    does not name takes the dimension's own label."""
    component = envelope["component"]
    description = envelope.get("description") or {}
    dimensions = ((description.get("about") or {}).get("drawn") or {}).get("dimensions") or ()
    column, label = None, None
    if dimensions and isinstance(dimensions[0], Mapping):
        prop = dimensions[0].get("property") or {}
        column, label = prop.get("ref"), prop.get("label")
    elif component["type"] == "bar_chart":
        column = component["category_axis"].get("category_dimension")
    nouns = role_nouns(column)
    if nouns == MEMBER_NOUNS and isinstance(label, str) and label:
        return label, label if label.endswith("s") else f"{label}s"
    return nouns


def _ranking_clause(description: Mapping[str, Any], *, drawn: int) -> str:
    """The clause "from the top 10 providers" for a card whose steps rank and keep the N it draws
    whole, else empty."""
    for step in reversed(description.get("steps") or ()):
        if not isinstance(step, Mapping) or step.get("op") != "rank":
            continue
        params = step.get("params") or {}
        limit = params.get("limit")
        kept = (step.get("kept") or {}).get("entities")
        if not isinstance(limit, int) or kept != drawn or drawn == 0:
            return ""
        rank_by = params.get("rank_by") or ()
        singular, plural = role_nouns(rank_by[0] if rank_by else None)
        end = "bottom" if params.get("order") == "ascending" else "top"
        return f"from the {end} {kept} {plural if kept != 1 else singular}"
    return ""


def _named_labels(component: Mapping[str, Any], description: Mapping[str, Any]) -> list[str]:
    """The names a card shows: its series labels and the values its description holds
    fixed, which keep their capitals at the start of a sentence."""
    labels = [str(one.get("label", "")) for one in component.get("series") or ()]
    for fixed in (description.get("about") or {}).get("fixed") or ():
        value = fixed.get("value") if isinstance(fixed, Mapping) else None
        if isinstance(value, Mapping) and isinstance(value.get("label"), str):
            labels.append(value["label"])
    return labels


def _sentence_case(text: str, *, names: Sequence[str]) -> str:
    """`text` with its first letter lowercased, unless its first word is an acronym or
    starts one of `names`."""
    word = text.split(" ", 1)[0]
    if not word or not word[0].isupper() or not word[1:].islower():
        return text
    if any(name.split(" ", 1)[0] == word for name in names):
        return text
    return text[0].lower() + text[1:]


def _drawn_end(envelope: Mapping[str, Any]) -> str | None:
    """The last period the card draws: its description's drawn period, else the
    component's window, period or rows."""
    description = envelope.get("description") or {}
    period = ((description.get("about") or {}).get("drawn") or {}).get("period") or {}
    if period.get("end"):
        return str(period["end"])
    component = envelope["component"]
    match component["type"]:
        case "line_chart":
            return component["x_axis"]["window"]["end"]
        case "bar_chart":
            axis = component["category_axis"]
            return axis["period"] if axis["mode"] == "entity" else axis["window"]["end"]
        case "stat_card":
            return component["period"]
        case "table":
            periods = [str(row["period"]) for row in component["rows"]]
            return max(periods) if periods else None
    return None


def _subject(envelope: Mapping[str, Any]) -> str:
    """What an undescribed component shows, from its structured fields, with a
    lowercase first word as `_sentence_case` writes it."""
    component = envelope["component"]
    match component["type"]:
        case "line_chart":
            window = component["x_axis"]["window"]
            text = _spanned(
                one_line(component["y_axis"]["label"]),
                f" for {_counted(envelope)}",
                span_words(window["start"], window["end"]),
            )
        case "bar_chart":
            axis = component["category_axis"]
            span = (
                str(axis["period"])
                if axis["mode"] == "entity"
                else span_words(axis["window"]["start"], axis["window"]["end"])
            )
            text = _spanned(
                one_line(component["value_axis"]["label"]), f" for {_counted(envelope)}", span
            )
        case "table":
            rows = component["rows"]
            dimensions = [one_line(label) for label in _row_labels(component)]
            periods = sorted({str(row["period"]) for row in rows})
            text = f"{len(rows):,} rows by {_and(dimensions)}"
            if periods:
                text = f"{text}, {span_words(periods[0], periods[-1])}"
        case "stat_card":
            text = f"{one_line(component['label'])}, {component['period']}"
        case _:
            return describe(component)
    names = [str(one.get("label", "")) for one in component.get("series") or ()]
    return _md(_sentence_case(text, names=names))


def _spanned(label: str, rest: str, span: str) -> str:
    """`label` then `rest`, then `span` unless `label` states it already
    (`common.reading.periods.states_span`)."""
    text = f"{label}{rest}"
    return text if not span or states_span(label, span) else f"{text}, {span}"


def _counted(envelope: Mapping[str, Any]) -> str:
    """Up to `MAX_NAMED_ENTITIES` labels of what a chart draws by name, else their
    count with its noun (`_member_nouns`)."""
    labels = [one_line(one["label"]) for one in envelope["component"]["series"]]
    if len(labels) > MAX_NAMED_ENTITIES:
        return f"{len(labels):,} {_member_nouns(envelope)[1]}"
    return _and(labels)


def _and(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _change_text(entry: Mapping[str, Any]) -> str:
    """One changed field: `field prior to new`, or what is known of it."""
    field = _clip(str(entry["field"]), MAX_LABEL_CHARS)
    if "new" not in entry:
        return f"{field} changed"
    prior, new = entry.get("prior"), entry["new"]
    if new is None:
        return f"{field} cleared"
    if prior is None:
        return f"{field} set to {_scalar_text(new)}"
    return f"{field} {_scalar_text(prior)} to {_scalar_text(new)}"


def _scalar_text(value: Any) -> str:
    return _clip(value if isinstance(value, str) else json.dumps(value), MAX_LABEL_CHARS)


def _entities(series: Sequence[Mapping[str, Any]]) -> str:
    return _named([_clip(one["label"], MAX_LABEL_CHARS) for one in series])


def _named(names: Sequence[str]) -> str:
    """Up to `MAX_NAMED_ENTITIES` names, then a count of the rest."""
    shown = list(names[:MAX_NAMED_ENTITIES])
    if len(names) > MAX_NAMED_ENTITIES:
        shown.append(f"{len(names) - MAX_NAMED_ENTITIES:,} more")
    if len(shown) == 1:
        return shown[0]
    return f"{', '.join(shown[:-1])} and {shown[-1]}"


def _span(periods: Sequence[str]) -> str:
    """The first and last of `periods`, in order, as labelled; one label where they are one."""
    if not periods:
        return "no periods"
    if periods[0] == periods[-1]:
        return periods[0]
    return f"{periods[0]} to {periods[-1]}"


def _bounded(text: str) -> str:
    """`text` whole when it fits `MAX_PROJECTION_BYTES`, else cut after its
    last whole line that fits and closed with `PROJECTION_CUT_NOTICE`."""
    if len(text.encode()) <= MAX_PROJECTION_BYTES:
        return text
    budget = MAX_PROJECTION_BYTES - len(f"\n\n{PROJECTION_CUT_NOTICE}".encode())
    head = text.encode()[:budget].decode(errors="ignore")
    head = head.rpartition("\n")[0] or head
    return f"{head.rstrip()}\n\n{PROJECTION_CUT_NOTICE}"


def _clip(text: str, limit: int) -> str:
    """`text` on one line, cut to `limit` characters with an ellipsis."""
    flat = one_line(text)
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _md(text: str) -> str:
    """`text` with every Markdown-active character escaped."""
    return _MARKDOWN_ACTIVE.sub(r"\\\1", text)
