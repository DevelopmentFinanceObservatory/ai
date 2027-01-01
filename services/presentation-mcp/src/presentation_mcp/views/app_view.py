"""The MCP App view: a resolved revision as a Prefab shell and the data it binds, in the look of a
website Studio card.

Some hosts pass `structuredContent` to the model, so the shell has the layout and words and no data
value. The values travel in `_meta` as `view_state`, which the renderer page merges into the shell.
The view makes no further call, so any host and MCP session can draw it.

Prefab has no logarithmic axis and none that runs down, so a chart on a log axis or of ranks is a
table. Prefab evaluates double braces in the strings it draws, so they are broken by a zero-width
space.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from prefab_ui.components import (
    H3,
    Accordion,
    AccordionItem,
    Column,
    Component,
    DataTable,
    DataTableColumn,
    Div,
    Link,
    Muted,
    Small,
    Span,
    Text,
)
from prefab_ui.components.charts import BarChart, ChartSeries, LineChart
from prefab_ui.components.control_flow import If

from presentation_mcp.projection.card_facts import (
    CardFacts,
    Reading,
    Source,
    card_facts,
    change_text,
    half_up,
    shared_unit,
    value_reading,
)
from presentation_mcp.projection.projection import (
    MAX_SOURCES,
    citation_text,
    describe,
    freshness_text,
    source_url,
    sources_for,
    title_text,
    warning_texts,
)
from presentation_mcp.views.theme import SERIES_COLOURS, SERIES_COLOURS_LIGHT, themed_app

# A bar chart with more bars, or a category label longer than `_LONG_LABEL`, lays out horizontally
# so that its labels stay readable.
_MANY_BARS = 8
_LONG_LABEL = 12
_TABLE_PAGE_SIZE = 20
# The website's `compact()` steps.
_COMPACT_STEPS = ((1e9, "B"), (1e6, "M"), (1e3, "K"))

_LOG_AXIS_NOTE = (
    "The value axis is logarithmic, which this view cannot draw, so the values show as a table."
)
_RANKS_NOTE = (
    "The values are ranks, and this view cannot draw rank 1 at the top, so they show as a table."
)
# Drawn while `loaded` is false: the host dropped the result's `_meta`, or drew with a cached page
# that lacks the merge script. It is in the layout and not in the state, because a host may give
# `structuredContent` to the model, which would read it as a live error.
_NO_DATA = "This view could not read its data. Restarting the app loads the current view."

_TEMPLATE_OPEN = re.compile(r"\{(?=\{)")

type _Body = list[Component]
type _Data = dict[str, Any]


@dataclass(frozen=True, slots=True)
class PlottedSeries:
    key: str
    label: str
    colour: str
    light_colour: str


@dataclass(frozen=True, slots=True)
class ChartModel:
    """A line or bar chart as the view and the chart image draw it, so that the two agree.

    `percent` says that every series reads as a per cent and binds as fractions. Otherwise each
    series is scaled by its reading, and the axis bounds by the scale the series share, or not at
    all. `ordinal` says that the values are ranks. `table_note` is why the view draws a table and no
    chart. A point with only a status has no key in its row.
    """

    kind: Literal["line_chart", "bar_chart"]
    title: str
    caption: str | None
    x_key: Literal["period", "category"]
    x_label: str
    series: tuple[PlottedSeries, ...]
    legend: bool
    horizontal: bool
    percent: bool
    ordinal: bool
    table_note: str | None
    axis_min: float | None
    axis_max: float | None
    rows: tuple[dict[str, Any], ...]
    source_line: str


def chart_model(envelope: Mapping[str, Any]) -> ChartModel | None:
    """`None` for a member that is no line or bar chart. The text is the envelope's as written, so
    pass one already made inert where Prefab draws it.
    """
    component = envelope["component"]
    kind = component["type"]
    axis = _value_axis(component)
    if axis is None:
        return None
    series = component["series"]
    entity = kind == "bar_chart" and component["category_axis"]["mode"] == "entity"
    bounds = axis.get("range") or {}
    facts = card_facts(envelope)
    readings = [value_reading(one["unit"], facts.points_of) for one in series]
    percent = all(reading.kind == "per_cent" for reading in readings)
    labels = _series_labels(series, readings, facts.points_of)
    if entity:
        x_key, x_label = "category", component["category_axis"]["category_dimension"]
        plotted = (_plotted("value", axis["label"], 0),)
        rows = tuple(
            _datum({"category": label}, "value", one["points"][0], reading, percent=percent)
            for one, label, reading in zip(series, labels, readings, strict=True)
        )
    else:
        x_key, x_label = "period", "Period"
        plotted = tuple(_plotted(f"s{i}", label, i) for i, label in enumerate(labels))
        rows = _period_rows(series, readings, percent=percent)
    scales = {reading.places for reading in readings}
    scale = readings[0] if len(scales) == 1 else None
    ordinal = envelope.get("ordinal") is True
    log = axis["scale"] == "log"
    return ChartModel(
        kind=kind,
        title=title_text(component) or describe(component),
        caption=_caption(component, axis, facts.points_of),
        x_key=x_key,
        x_label=x_label,
        series=plotted,
        legend=not entity,
        horizontal=entity
        and (len(series) > _MANY_BARS or any(len(label) > _LONG_LABEL for label in labels)),
        percent=percent,
        ordinal=ordinal,
        table_note=_LOG_AXIS_NOTE if log else _RANKS_NOTE if ordinal else None,
        axis_min=_bound_value(bounds.get("min"), percent=percent, scale=scale),
        axis_max=_bound_value(bounds.get("max"), percent=percent, scale=scale),
        rows=rows,
        source_line=_source_label(facts),
    )


def plots_as_chart(envelope: Mapping[str, Any]) -> bool:
    """Whether the chart image draws the envelope. It reads two fields, so a caller can ask before
    paying for the model's rows.
    """
    axis = _value_axis(envelope["component"])
    return axis is not None and axis["scale"] != "log"


def app_shell(envelope: Mapping[str, Any], *, base_url: str) -> dict[str, Any]:
    envelope = _inert(envelope)
    component = envelope["component"]
    facts = card_facts(envelope)
    title = title_text(component)
    head: list[Component] = [H3(title or describe(component), css_class="dfo-title")]
    chart = chart_model(envelope)
    if chart is not None and chart.caption is not None:
        head.append(Small(chart.caption, css_class="dfo-caption"))
    children: list[Component] = [Div(css_class="dfo-head", children=head)]
    if chart is not None:
        children.extend(_chart_body(chart))
    else:
        body = _BODIES.get(component["type"])
        if body is not None:
            children.extend(body(component, facts))
    data = _data(component, facts, chart)
    if data is not None:
        children.append(If("!loaded", children=[Muted(_NO_DATA)]))
    children.append(_footer(component, facts, described=title is None))
    if data is None:
        card = Column(children=children, css_class="dfo-card")
        return themed_app(card, base_url=base_url).to_json()

    # The renderer draws a binding to a missing key as its literal template, so every key starts
    # empty.
    empty = {key: [] if isinstance(value, list) else "" for key, value in data.items()}
    return themed_app(
        Column(children=children, css_class="dfo-card"),
        base_url=base_url,
        state={"data": empty, "loaded": False},
    ).to_json()


def view_state(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The state the view takes from `_meta`. `loaded` hides the no-data sentence."""
    return {"data": app_data(envelope), "loaded": True}


def app_data(envelope: Mapping[str, Any]) -> dict[str, Any]:
    envelope = _inert(envelope)
    return _data(envelope["component"], card_facts(envelope), chart_model(envelope)) or {}


def notice_view(text: str, *, base_url: str) -> dict[str, Any]:
    return themed_app(Column(children=[Text(_inert(text))]), base_url=base_url).to_json()


def _chart_body(chart: ChartModel) -> _Body:
    if chart.table_note is not None:
        headers = {chart.x_key: chart.x_label, **{one.key: one.label for one in chart.series}}
        numeric = {one.key for one in chart.series}
        number = "percent:1" if chart.percent else "number"
        table = _data_table(headers, len(chart.rows), numeric=numeric, number=number)
        return [Small(chart.table_note), table]
    series = [
        ChartSeries(dataKey=one.key, label=one.label, color=one.colour) for one in chart.series
    ]
    shared: dict[str, Any] = {
        "data": _bound("rows"),
        "series": series,
        "x_axis": chart.x_key,
        "show_legend": False,
        "value_format": "percent:1" if chart.percent else "compact",
    }
    plot: Component
    if chart.kind == "line_chart":
        plot = LineChart(**shared, show_dots=False)
    else:
        plot = BarChart(**shared, horizontal=chart.horizontal)
    return [_legend(chart.series), plot] if chart.legend else [plot]


_TABLE_FORMATS = {"plain": "number", "per_cent": "percent:1", "points": "number"}


def _table_body(component: Mapping[str, Any], facts: CardFacts) -> _Body:
    """The value column is numeric where every row reads one way. Otherwise its cells are text, and
    sort as text.
    """
    rows = component["rows"]
    columns = component["columns"]
    headers = [column["label"] for column in columns]
    if shared_unit([row["unit"] for row in rows], points_of=facts.points_of) is None:
        headers.append("Unit")
    reading = _one_reading(rows, facts)
    value_keys = {f"c{i}" for i, column in enumerate(columns) if column["key"] == "value"}
    table = _data_table(
        {f"c{i}": header for i, header in enumerate(headers)},
        len(rows),
        numeric=set() if reading is None else value_keys,
        number=_TABLE_FORMATS[reading.kind] if reading is not None else "number",
    )
    return [table]


def _stat_body(component: Mapping[str, Any], facts: CardFacts) -> _Body:
    del facts
    amount = Text(
        Span(_bound("value")),
        Span(_bound("unit"), css_class="dfo-stat-unit"),
        css_class="dfo-stat-value",
    )
    change = [Muted(_bound("change"))] if component.get("change") is not None else []
    return [amount, Muted(component["period"]), *change]


def _note_body(component: Mapping[str, Any], facts: CardFacts) -> _Body:
    del facts
    return [Text(component["text"])]


def _source_body(component: Mapping[str, Any], facts: CardFacts) -> _Body:
    return _source_lines(sources_for(facts, component["source_refs"]))


_BODIES: dict[str, Callable[[Mapping[str, Any], CardFacts], _Body]] = {
    "table": _table_body,
    "stat_card": _stat_body,
    "note_narration": _note_body,
    "source_card": _source_body,
}


def _data(component: Mapping[str, Any], facts: CardFacts, chart: ChartModel | None) -> _Data | None:
    if chart is not None:
        return {"rows": list(chart.rows)}
    data = _DATA.get(component["type"])
    return None if data is None else data(component, facts)


def _table_data(component: Mapping[str, Any], facts: CardFacts) -> _Data:
    columns = component["columns"]
    rows = component["rows"]
    unit = shared_unit([row["unit"] for row in rows], points_of=facts.points_of)
    numeric = _one_reading(rows, facts) is not None
    table_rows = []
    for row in rows:
        reading = value_reading(row["unit"], facts.points_of)
        cells = [_table_cell(row, column["key"], reading, numeric=numeric) for column in columns]
        if unit is None:
            cells.append(reading.unit_label(row["unit"]))
        table_rows.append({f"c{i}": cell for i, cell in enumerate(cells)})
    return {"rows": table_rows}


def _one_reading(rows: Sequence[Mapping[str, Any]], facts: CardFacts) -> Reading | None:
    readings = {value_reading(row["unit"], facts.points_of) for row in rows}
    return readings.pop() if len(readings) == 1 else None


def _stat_data(component: Mapping[str, Any], facts: CardFacts) -> _Data:
    """A plain amount is compact, its magnitude split onto the unit as on the website's card. A per
    cent or points amount is its rounded figure, never compacted.
    """
    value, unit = component["value"], component["unit"]
    reading = value_reading(unit, facts.points_of)
    if reading.kind == "plain":
        amount, _, magnitude = _compact(value).partition(" ")
        words = " ".join(part for part in (magnitude, reading.unit_label(unit)) if part)
    else:
        amount, words = reading.figure(value), reading.unit_label(unit)
    data: _Data = {"value": amount, "unit": words}
    change = component.get("change")
    if change is not None:
        data["change"] = f"Change: {change_text(change, unit, number=_compact)}."
    return data


_DATA: dict[str, Callable[[Mapping[str, Any], CardFacts], _Data]] = {
    "table": _table_data,
    "stat_card": _stat_data,
}


def _bound(key: str) -> str:
    return f"{{{{ data.{key} }}}}"


def _value_axis(component: Mapping[str, Any]) -> Mapping[str, Any] | None:
    kind = component["type"]
    if kind == "line_chart":
        return component["y_axis"]
    if kind == "bar_chart":
        return component["value_axis"]
    return None


def _plotted(key: str, label: str, index: int) -> PlottedSeries:
    return PlottedSeries(
        key=key,
        label=label,
        colour=SERIES_COLOURS[index % len(SERIES_COLOURS)],
        light_colour=SERIES_COLOURS_LIGHT[index % len(SERIES_COLOURS_LIGHT)],
    )


def _caption(
    component: Mapping[str, Any], axis: Mapping[str, Any], points_of: str | None
) -> str | None:
    if not axis["label"]:
        return None
    unit = shared_unit([one["unit"] for one in component["series"]], points_of=points_of)
    return ", ".join(part for part in (axis["label"], unit) if part)


def _period_rows(
    series: Sequence[Mapping[str, Any]], readings: Sequence[Reading], *, percent: bool
) -> tuple[dict[str, Any], ...]:
    by_period: dict[str, dict[str, Any]] = {}
    for i, (one, reading) in enumerate(zip(series, readings, strict=True)):
        for point in one["points"]:
            row = by_period.setdefault(point["period"], {"period": point["period"]})
            _datum(row, f"s{i}", point, reading, percent=percent)
    return tuple(by_period[period] for period in sorted(by_period))


def _legend(series: Sequence[PlottedSeries]) -> Div:
    return Div(
        css_class="dfo-legend",
        children=[
            Div(
                css_class="dfo-legend-item",
                children=[
                    Span(
                        "",
                        css_class="dfo-legend-swatch",
                        style={
                            "--series-dark": one.colour,
                            "--series-light": one.light_colour,
                        },
                    ),
                    Span(one.label),
                ],
            )
            for one in series
        ],
    )


def _series_labels(
    series: Sequence[Mapping[str, Any]], readings: Sequence[Reading], points_of: str | None
) -> list[str]:
    if shared_unit([one["unit"] for one in series], points_of=points_of) is not None:
        return [one["label"] for one in series]
    labels = []
    for one, reading in zip(series, readings, strict=True):
        words = "per cent" if reading.kind == "per_cent" else reading.unit_label(one["unit"])
        labels.append(f"{one['label']} ({words or 'no unit'})")
    return labels


def _data_table(
    headers: Mapping[str, str], row_count: int, *, numeric: Collection[str], number: str
) -> DataTable:
    return DataTable(
        columns=[
            DataTableColumn(
                key=key, header=header, sortable=True, format=number if key in numeric else None
            )
            for key, header in headers.items()
        ],
        rows=_bound("rows"),
        paginated=row_count > _TABLE_PAGE_SIZE,
        page_size=_TABLE_PAGE_SIZE,
    )


def _bound_value(value: float | None, *, percent: bool, scale: Reading | None) -> float | None:
    """An authored axis bound as the chart binds it. `None` also where the series scale differently,
    since a bound in stored units then fits no one series.
    """
    if value is None:
        return None
    if percent:
        return value
    return None if scale is None else scale.scaled(value)


def _datum(
    row: dict[str, Any],
    key: str,
    point: Mapping[str, Any],
    reading: Reading,
    *,
    percent: bool,
) -> dict[str, Any]:
    """`row` with `point`'s exact value, so that a series of small values keeps its shape. Prefab's
    tooltip can differ from the text's figure at a rounding tie.
    """
    if "value" in point:
        row[key] = point["value"] if percent else reading.scaled(point["value"])
    return row


def _table_cell(row: Mapping[str, Any], key: str, reading: Reading, *, numeric: bool) -> Any:
    """A `numeric` cell binds the rounded value, so that Prefab writes the text's figure and the
    column sorts by it.
    """
    if key == "period":
        return row["period"]
    if key == "value":
        if "value" not in row:
            return row.get("status")
        value = row["value"]
        if not numeric:
            return reading.figure(value)
        return reading.rounded(value)
    return row["dimensions"].get(key, "")


def _compact(value: float) -> str:
    """`value` as the website's `compact()` writes it. That rounds the exact binary value for
    billions, millions and thousands (`toFixed`), and the shortest decimal form for anything
    smaller (`Intl.NumberFormat`), so 1.005 gives "1.01".
    """
    for step, letter in _COMPACT_STEPS:
        if abs(value) >= step:
            return f"{half_up(Decimal(value / step), 1)} {letter}"
    text = f"{half_up(Decimal(repr(value)), 2):,f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _source_label(facts: CardFacts) -> str:
    """The footer's source names and the count of caveats. The website counts indicators there,
    which the envelope does not name.
    """
    names = [source.name for source in sources_for(facts)]
    parts = names[:MAX_SOURCES] or ["More info"]
    if len(names) > MAX_SOURCES:
        parts.append(f"{len(names) - MAX_SOURCES} more sources")
    caveats = len(facts.caveats)
    if caveats:
        parts.append(f"{caveats} caveat{'' if caveats == 1 else 's'}")
    return " · ".join(parts)


def _source_lines(sources: Sequence[Source]) -> list[Component]:
    lines: list[Component] = []
    for source in sources[:MAX_SOURCES]:
        parts = [source.name]
        if source.licence:
            parts.append(f"licence {source.licence}")
        if source.retrieved:
            parts.append(f"retrieved {source.retrieved}")
        lines.append(Small(", ".join(parts)))
        url = source_url(source)
        if url is not None:
            lines.append(Link(url, href=url))
    if len(sources) > MAX_SOURCES:
        lines.append(Muted(f"And {len(sources) - MAX_SOURCES} more sources."))
    return lines


def _footer(component: Mapping[str, Any], facts: CardFacts, *, described: bool) -> Div:
    """The source line, which opens the card's details, and the "Built with" mark. A card with no
    details gets the mark alone.
    """
    details: list[Component] = [] if described else [Muted(f"{describe(component)}.")]
    rows = component.get("rows") if component["type"] == "table" else None
    units = [row["unit"] for row in rows] if rows else []
    unit = shared_unit(units, points_of=facts.points_of)
    if unit:
        details.append(Muted(f"Unit: {unit}."))
    if component["type"] != "source_card":
        details.extend(_source_lines(sources_for(facts)))
    freshness = freshness_text(facts)
    if freshness is not None:
        details.append(Muted(freshness))
    details.extend(Muted(text) for text in warning_texts(facts))
    citation = citation_text(facts)
    if citation is not None:
        details.append(Muted(citation))
    mark = Span("Built with", css_class="dfo-built-with")
    if not details:
        return Div(css_class="dfo-chrome", children=[mark])
    item = AccordionItem(
        _source_label(facts), children=[Column(children=details, css_class="dfo-details")]
    )
    return Div(
        css_class="dfo-chrome",
        children=[Accordion(children=[item], css_class="dfo-more"), mark],
    )


def _inert(tree: Any) -> Any:
    if isinstance(tree, str):
        return _TEMPLATE_OPEN.sub("{\u200b", tree)
    if isinstance(tree, list):
        return [_inert(item) for item in tree]
    if isinstance(tree, dict):
        return {key: _inert(value) for key, value in tree.items()}
    return tree
