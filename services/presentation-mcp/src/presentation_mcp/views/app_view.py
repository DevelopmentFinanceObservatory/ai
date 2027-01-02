"""The MCP App view: a resolved revision as a Prefab shell and the data it binds.

write_component and describe_component return `app_shell` as a result's
`structuredContent` to a client `server._view_support` answers as an MCP Apps
host, which draws it with Prefab's renderer, the tools' `ui://` resource. Some
hosts pass `structuredContent` to the model, so the shell holds the
component's layout and words and no data value. The values the view binds
travel in the same result's `_meta`, which hosts keep from the model, as
`view_state`: `app_data` under `data` and `loaded` true. The renderer page
merges that into the shell's state (`theme.renderer_html`), where the chart,
table, or stat binds the points, rows, or headline value. The shell's own
state holds empty values and `loaded` false, and a conditional branch
(Prefab's `If`) draws `_NO_DATA` only while `loaded` is false, so a host that
drops `_meta` or draws with an older cached page shows that sentence in place
of a blank chart. The sentence is part of the shell's layout, and the state
holds no words: a host that passes `structuredContent` to the model would
otherwise hand it a sentence that reads as a live error even where the chart
drew.
The view makes no further call, so any host and any MCP session can draw it.
A note_narration or source_card holds no data value, so its shell draws
whole.

The card follows a website Studio card. Its face holds one title (the
model-authored title, or the derived description for a member without
one); for a line or bar chart, a caption under it naming the value axis's
metric and the series' shared unit; the body; and a footer row: the source
names, with a count of caveats where the card carries any, on
the left and a "Built with" DFO mark on the right. The source line opens an
accordion below it holding the rest: the description, a table's shared
unit, each source with its licence, retrieval date, and link, the freshness
line, every warning whole, and the citation. Each view forces Prefab's light mode,
since the website card is light only. Every view is a `theme.themed_app`, so
its payload names, by URL, the stylesheet that defines the `dfo-*` classes,
the info icon, and the DFO logo (a payload is model-visible in some hosts, so
the CSS itself stays out of it), and the series colours are hex values in the
chart and legend props.

Each catalogue member maps to one Prefab component: line_chart to
`LineChart` without Prefab dots (a value with no value on either side shows
as a round-capped dot from the theme CSS), bar_chart to `BarChart`, table to
`DataTable`, stat_card to a headline amount with its unit in a lighter weight,
note_narration and source_card to text. Each value reads by its own unit's
`projection.value_reading`, the rule the text projection and the chart image
share. Chart ticks use Prefab's `compact` format, or `percent:1` where every
value is a relative growth, bound as a fraction; otherwise a per cent or
points value plots scaled (`Reading.scaled`), so a stored 0.3158 plots as
31.58. Points read under the unit "percentage points", and a chart mixing
units names each series' unit words in its label ("GDP growth (per cent)").
A table whose rows read one way binds each value as its figure rounds it
(`Reading.rounded`) under `_TABLE_FORMATS`; one whose rows read in different
ways binds each value cell as its reading's text, since one column format
cannot fit them all. Prefab writes `percent:1` as `(n * 100).toFixed(1)`, so
a view's per cent keeps a trailing ".0" and no "+" ("31.0%" beside the text's
"+31%"), and a chart tooltip of a tiny fall reads "-0.0%". A period-axis chart draws its own legend above the plot, a swatch
and label per series, as the website does. An entity-axis bar chart has
one series standing for its categories, so it has none. Prefab has no
logarithmic axis and no axis that runs down, so a line or bar chart whose value
axis is log, or whose values are ranks, draws as a `DataTable` of the same rows,
under a line saying why (`ChartModel.table_note`). Prefab draws a stat
value as given, so `app_data` formats a plain value and its change with
`_compact`, and a per cent or points value with its reading.

A result with nothing to draw still opens the renderer, so it gets
`notice_view`, a line of text saying why.

A line or bar chart is read once into a `ChartModel` (`chart_model`): the
title, caption, series labels and colours, rows, the horizontal-bar rule, why the
view draws a table, whether the values are ranks, and the value axis's authored
bounds. The view draws from it, and so
does `chart_image`, which turns it into a PNG for a host that cannot draw the
view, so the two agree. Prefab's charts take no axis bounds, so the view's
value axis spans zero and the data whatever the bounds, and the image alone
draws them. The image also draws ranks, down from rank 1.
`plots_as_chart` says whether the image draws the envelope at all, from the
member type and the value axis's scale, without building the rows.

The words come from `projection`'s helpers, so the view names labels,
sources, and warnings in the text projection's terms.

Prefab's renderer evaluates `{{ ... }}` in the strings it draws, so both
`app_shell` and `app_data` read the envelope with each `{{` in its strings
broken by a zero-width space, and payload text always draws as written.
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

# A bar chart with more bars than this, or any category label longer than
# `_LONG_LABEL`, lays out horizontally so its labels stay readable.
_MANY_BARS = 8
_LONG_LABEL = 12
_TABLE_PAGE_SIZE = 20
# website's `compact()` steps.
_COMPACT_STEPS = ((1e9, "B"), (1e6, "M"), (1e3, "K"))

_LOG_AXIS_NOTE = (
    "The value axis is logarithmic, which this view cannot draw, so the values show as a table."
)
_RANKS_NOTE = (
    "The values are ranks, and this view cannot draw rank 1 at the top, so they show as a table."
)
# Drawn while the view's `loaded` flag is false, which stays so when the view
# never receives `view_state`: the host dropped the result's `_meta`, or it
# drew the view with a cached renderer page that lacks the merge script.
# Claude Desktop keeps a page until the app restarts, whatever
# URI the tools name. It sits in the layout and not in the state, because a
# host may hand `structuredContent` to the model, which would read it as a
# live error.
_NO_DATA = "This view could not read its data. Restarting the app loads the current view."

_TEMPLATE_OPEN = re.compile(r"\{(?=\{)")

type _Body = list[Component]
type _Data = dict[str, Any]


@dataclass(frozen=True, slots=True)
class PlottedSeries:
    """One series as a chart draws it: the row key holding its values, its
    label, and its line colour and the lighter half of its legend swatch."""

    key: str
    label: str
    colour: str
    light_colour: str


@dataclass(frozen=True, slots=True)
class ChartModel:
    """A line or bar chart as the view and the chart image draw it.

    Attributes:
        kind: The catalogue member, `line_chart` or `bar_chart`.
        title: The model-authored title, or the derived description.
        caption: The value axis's metric and the series' shared unit, or
            None where the axis names no metric.
        x_key: The row key of the category axis, `period`, or `category`
            for an entity-axis bar chart.
        x_label: The category axis's header where the chart draws as a
            table, "Period" or the entity axis's dimension.
        series: The plotted series in palette order. An entity-axis bar
            chart has one, keyed `value` and labelled with the value axis's
            metric, standing for all its bars.
        legend: Whether the chart draws a legend above the plot. An
            entity-axis bar chart has none.
        horizontal: Whether the bars lay out horizontally.
        percent: Whether every series reads as a per cent
            (`projection.value_reading`). Its values and axis bounds then bind
            as fractions, which the view and the chart image write as per
            cents. Otherwise each series binds scaled by its own reading, and
            the axis bounds by the one scale the series share, or not at all
            where their scales differ.
        ordinal: Whether the values are ranks, 1 being first, as the envelope
            states it. The chart image then runs down from rank 1.
        table_note: Why the view draws a table of the rows and no chart, a log
            value axis or ranks, or None where it draws the chart.
        axis_min: The value axis's authored lower bound, or None where the
            component leaves that side to the renderer.
        axis_max: The value axis's authored upper bound, or None likewise.
        rows: One row per category, the `x_key` then each series' value by
            its key. A point with only a status has no key in its row.
        source_line: The footer's source names and caveat count.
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
    """The envelope's chart, or None for a member that is not a line or bar
    chart. The text is the envelope's as written, and `app_shell` and `app_data`
    pass an envelope already made inert."""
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
    """Whether the chart image draws the envelope: a line or bar chart whose value
    axis is not logarithmic. The view draws a chart of these, but a table where the
    values are ranks (`ChartModel.table_note`). It reads two fields, so a caller can
    ask before paying for the model's rows."""
    axis = _value_axis(envelope["component"])
    return axis is not None and axis["scale"] != "log"


def app_shell(envelope: Mapping[str, Any], *, base_url: str) -> dict[str, Any]:
    """The envelope's view without its data, as Prefab's wire format.

    Args:
        envelope: The resolved revision,
            `{schema_version, catalog_version, component_id, revision, provenance, component}`, with
            a `description` on a described card.
        base_url: The public URL the view's theme stylesheet is served under.

    Returns:
        The `PrefabApp` JSON, ready for `structuredContent`.
    """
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

    # The renderer draws a binding to a missing key as its literal template,
    # so the state starts with every key the data will fill, each empty.
    empty = {key: [] if isinstance(value, list) else "" for key, value in data.items()}
    return themed_app(
        Column(children=children, css_class="dfo-card"),
        base_url=base_url,
        state={"data": empty, "loaded": False},
    ).to_json()


def view_state(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The state `app_shell`'s view takes from the result's `_meta`: its
    `app_data` under `data`, and `loaded` true, which hides the view's
    no-data sentence."""
    return {"data": app_data(envelope), "loaded": True}


def app_data(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The values `app_shell`'s view binds.

    Returns:
        `rows` for a line chart, bar chart, or table; `value` and `unit`,
        and `change` where it has a change, for a stat card; nothing for a
        member without data values.
    """
    envelope = _inert(envelope)
    return _data(envelope["component"], card_facts(envelope), chart_model(envelope)) or {}


def notice_view(text: str, *, base_url: str) -> dict[str, Any]:
    """A view stating `text` alone, for a result with no revision to draw:
    a refusal, or a reply that carries no envelope or could not be drawn."""
    return themed_app(Column(children=[Text(_inert(text))]), base_url=base_url).to_json()


# --- bodies -------------------------------------------------------------------


def _chart_body(chart: ChartModel) -> _Body:
    """A line or bar chart with compact ticks and no legend of Prefab's,
    under the website's legend where it has one. Where the chart has a
    `table_note` it is a table of the same rows under that note."""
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


# The Prefab format of a table's value column by its one reading. A per cent binds
# its rounded fraction, which `percent:1` writes to the figure's one decimal, and
# points their rounded count, which `number` writes as the figure.
_TABLE_FORMATS = {"plain": "number", "per_cent": "percent:1", "points": "number"}


def _table_body(component: Mapping[str, Any], facts: CardFacts) -> _Body:
    """A sortable table of the rows. The value column is numeric where every row
    reads one way (`_one_reading`), in its `_TABLE_FORMATS` format; where they read
    differently its cells are text, and sort as text."""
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


# --- data ---------------------------------------------------------------------


def _data(component: Mapping[str, Any], facts: CardFacts, chart: ChartModel | None) -> _Data | None:
    """The values the view binds, or None for a member without data values."""
    if chart is not None:
        return {"rows": list(chart.rows)}
    data = _DATA.get(component["type"])
    return None if data is None else data(component, facts)


def _table_data(component: Mapping[str, Any], facts: CardFacts) -> _Data:
    """The table's rows, each value read by its own row's unit: bound as a number
    where every row reads one way (`_one_reading`), else as its reading's text."""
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
    """The one reading every row's value takes, or None where they read differently
    or there is no row."""
    readings = {value_reading(row["unit"], facts.points_of) for row in rows}
    return readings.pop() if len(readings) == 1 else None


def _stat_data(component: Mapping[str, Any], facts: CardFacts) -> _Data:
    """The amount and its unit, and the change where the card has one. A plain
    amount is compact, its magnitude split onto the unit as the website's stat
    card splits them; a per cent or points amount (`projection.value_reading`) is
    its rounded figure, never compacted, beside its unit's words."""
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


# --- helpers ------------------------------------------------------------------


def _bound(key: str) -> str:
    """A binding to `key` of the view's `data` state."""
    return f"{{{{ data.{key} }}}}"


def _value_axis(component: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The value axis of a line or bar chart, or None for any other member."""
    kind = component["type"]
    if kind == "line_chart":
        return component["y_axis"]
    if kind == "bar_chart":
        return component["value_axis"]
    return None


def _plotted(key: str, label: str, index: int) -> PlottedSeries:
    """The series at `index` in the palette's colours. Series take the
    palette in order and wrap."""
    return PlottedSeries(
        key=key,
        label=label,
        colour=SERIES_COLOURS[index % len(SERIES_COLOURS)],
        light_colour=SERIES_COLOURS_LIGHT[index % len(SERIES_COLOURS_LIGHT)],
    )


def _caption(
    component: Mapping[str, Any], axis: Mapping[str, Any], points_of: str | None
) -> str | None:
    """A chart's metric and the series' shared unit (`shared_unit`),
    "percentage points" for points, the line under its title, or None where
    the value axis names no metric."""
    if not axis["label"]:
        return None
    unit = shared_unit([one["unit"] for one in component["series"]], points_of=points_of)
    return ", ".join(part for part in (axis["label"], unit) if part)


def _period_rows(
    series: Sequence[Mapping[str, Any]], readings: Sequence[Reading], *, percent: bool
) -> tuple[dict[str, Any], ...]:
    """One row per period, one key per series, each value bound by its series'
    reading (`_datum`), a missing or withheld point left out."""
    by_period: dict[str, dict[str, Any]] = {}
    for i, (one, reading) in enumerate(zip(series, readings, strict=True)):
        for point in one["points"]:
            row = by_period.setdefault(point["period"], {"period": point["period"]})
            _datum(row, f"s{i}", point, reading, percent=percent)
    return tuple(by_period[period] for period in sorted(by_period))


def _legend(series: Sequence[PlottedSeries]) -> Div:
    """The website's legend: a row of checkered swatches in each series'
    colour pair, each beside its label."""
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
    """Each series' label, with its unit's words where the series' units differ:
    "per cent" for a per cent, which then plots scaled, else `unit_words`."""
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
    """A sortable table of the bound rows, one column per `headers` key,
    the `numeric` keys' values in the Prefab format `number`."""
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
    """An authored axis bound as the chart binds it: a fraction on a `percent`
    chart, else scaled by `scale`, the reading whose scale every series shares.
    None where the side is open, or where the series scale differently, since a
    bound in stored units then fits no one series."""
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
    """`row` with `point`'s value under `key`, where the point has one: as
    stored on a `percent` chart, whose `percent:1` format multiplies the
    fraction by 100, else scaled by `reading`. A chart plots the exact value, so
    a series of small values keeps its shape; its tooltip is Prefab's
    `(n * 100).toFixed(1)` of that value, which can differ from the text's
    figure at a rounding tie."""
    if "value" in point:
        row[key] = point["value"] if percent else reading.scaled(point["value"])
    return row


def _table_cell(row: Mapping[str, Any], key: str, reading: Reading, *, numeric: bool) -> Any:
    """One cell of a bound table row. A `numeric` value cell binds `reading`'s
    `rounded` value, so Prefab's format writes the text's figure and the column
    sorts by it; any other value cell is `reading`'s figure as text."""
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
    """`value` as website's `compact()` writes it: billions, millions, or
    thousands to one decimal with a spaced letter ("1.2 B"), anything smaller
    to at most two decimals with en-US grouping, a value that rounds to zero
    reading an unsigned "0".

    The website rounds the first with `toFixed`, which rounds the float's
    exact binary value, and the second with `Intl.NumberFormat`, which
    rounds its shortest decimal form, so 1.005 gives "1.01". Both round
    halves away from zero.
    """
    for step, letter in _COMPACT_STEPS:
        if abs(value) >= step:
            return f"{half_up(Decimal(value / step), 1)} {letter}"
    text = f"{half_up(Decimal(repr(value)), 2):,f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _source_label(facts: CardFacts) -> str:
    """The footer's source names, or "More info" for a card without sources,
    then the count of caveats where the card carries any.

    The website adds the count of indicators behind the card. The envelope
    names none, so the label counts caveats in its place.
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
    """Each source's name, licence, and retrieval date, each but the name
    where the card states it, linked where https."""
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
    """The footer row: the source line, which opens the card's details, and
    the "Built with" mark. The details are the description (unless the title
    already is it), a table's shared unit (a chart's is in its caption),
    sources (a source card lists its own on the face), freshness, every
    warning, and the citation. A card with no details, a narration note that
    carries lineage alone, gets the mark without the source line."""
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
    """`tree` with every `{{` in a string broken by a zero-width space."""
    if isinstance(tree, str):
        return _TEMPLATE_OPEN.sub("{\u200b", tree)
    if isinstance(tree, list):
        return [_inert(item) for item in tree]
    if isinstance(tree, dict):
        return {key: _inert(value) for key, value in tree.items()}
    return tree
