"""A line or bar chart as a PNG, for a host that cannot draw the MCP App view.

It draws the view's card face and follows Prefab's chart style and Recharts' tick rules, so the two
agree. They differ where Prefab cannot draw it: authored axis bounds, and ranks, which run down from
rank 1 and which the view draws as a table. A log value axis has no image.

resvg keeps the GIL while it rasterises, so `chart_worker` runs this in another process, and the
limits below bound the work per render. Only the vendored Outfit is loaded, so that the PNG is the
same on any machine and label widths fit as drawn.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import resvg_py
from fontTools.ttLib import TTFont

from presentation_mcp.projection.card_facts import per_cent_text
from presentation_mcp.views.app_view import ChartModel, PlottedSeries, chart_model, plots_as_chart
from presentation_mcp.views.theme import DFO_LOGO

FONTS_DIR = Path(__file__).with_name("fonts")
_OUTFIT = {300: "Outfit-Light.ttf", 400: "Outfit-Regular.ttf", 700: "Outfit-Bold.ttf"}

WIDTH = 500
ZOOM = 2
_PAD = 16
_GAP = 16
_PLOT_HEIGHT = 200
_PLOT_MARGIN = 5
_TICK_MARGIN = 8
_TICK_COUNT = 5
_MIN_TICK_GAP = 5
_BAR_RADIUS = 4
_BAR_GAP = 4
# For a point with no neighbour, which a line cannot draw.
_DOT_RADIUS = 2.5
_BAR_CATEGORY_GAP = 0.1
_MAX_SERIES = 8
# Gives each bar at least the 8 px line of its label.
_MAX_ACROSS = 24
_MAX_BARS = 200
_MAX_POINTS = 2400
_MAX_HEIGHT = 600
_MAX_GUTTER = 0.4
_SWATCH = 10
_SWATCH_TILE = 6
_LOGO_WIDTH = 26

_FOREGROUND = "#484842"
_MUTED = "#5e5e52"
_CAPTION = "#abb4b7"
_GRID = "#ececdb"
_BACKGROUND = "#ffffff"

_COMPACT_STEPS = ((12, "T"), (9, "B"), (6, "M"), (3, "K"))
# Enough digits for the exact difference of any two floats' shortest forms.
_PRECISION = 700
_NOT_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


@dataclass(frozen=True, slots=True)
class _Type:
    weight: int
    size: float
    line_height: float = 1.3
    spacing: float = -0.01


_TITLE = _Type(300, 12, line_height=1.1)
_CAPTION_TYPE = _Type(400, 10)
_LEGEND = _Type(400, 10)
_TICK = _Type(700, 8, line_height=1.0, spacing=0.0)
_FOOTER = _Type(300, 12)
_BUILT_WITH = _Type(300, 8, line_height=1.1)


def chart_png(envelope: Mapping[str, Any]) -> bytes | None:
    svg = chart_svg(envelope)
    if svg is None:
        return None
    return _rasterise(svg)


def warm() -> None:
    for weight in _OUTFIT:
        _metrics(weight)
    _rasterise(
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" font-family="Outfit">'
        '<text y="8" font-size="8">0</text></svg>'
    )


def _rasterise(svg: str) -> bytes:
    return resvg_py.svg_to_bytes(
        svg_string=svg,
        zoom=ZOOM,
        skip_system_fonts=True,
        font_dirs=[str(FONTS_DIR)],
        font_family="Outfit",
    )


def chart_svg(envelope: Mapping[str, Any]) -> str | None:
    chart = chart_model(envelope) if plots_as_chart(envelope) else None
    if chart is None or not _within_limits(chart):
        return None
    parts: list[str] = []
    inner = WIDTH - 2 * _PAD
    y = float(_PAD)

    for line in _wrap(chart.title, _TITLE, inner):
        parts.append(_text(line, _PAD, y, _TITLE, _MUTED))
        y += _line(_TITLE)
    if chart.caption is not None:
        y += 4
        for line in _wrap(chart.caption, _CAPTION_TYPE, inner):
            parts.append(_text(line, _PAD, y, _CAPTION_TYPE, _MUTED))
            y += _line(_CAPTION_TYPE)
    y += _GAP

    if chart.legend:
        y = _legend(parts, chart.series, y, inner) + _GAP

    if chart.horizontal:
        plot_bottom = _horizontal_bars(parts, chart, y, inner)
    else:
        plot_bottom = _vertical_chart(parts, chart, y, inner)
    if plot_bottom is None:
        return None
    y = _footer(parts, chart.source_line, plot_bottom + _GAP, inner) + _PAD

    height = math.ceil(y)
    if height > _MAX_HEIGHT:
        return None
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" font-family="Outfit">'
        f'<rect width="{WIDTH}" height="{height}" fill="{_BACKGROUND}"/>'
        f"{''.join(parts)}</svg>"
    )


def _within_limits(chart: ChartModel) -> bool:
    marks = len(chart.rows) * len(chart.series)
    if chart.horizontal:
        limit = _MAX_ACROSS
    elif chart.kind == "bar_chart":
        limit = _MAX_BARS
    else:
        limit = _MAX_POINTS
    return len(chart.series) <= _MAX_SERIES and marks <= limit


def _legend(parts: list[str], series: Sequence[PlottedSeries], top: float, inner: float) -> float:
    """Returns the bottom of the last row."""
    row = _line(_LEGEND)
    x, y = float(_PAD), top
    for i, one in enumerate(series):
        width = _SWATCH + 4 + _width(one.label, _LEGEND)
        if x > _PAD and x + width > _PAD + inner:
            x, y = float(_PAD), y + row
        tile = _SWATCH_TILE / 2
        parts.append(
            f'<defs><pattern id="swatch{i}" width="{_SWATCH_TILE}" height="{_SWATCH_TILE}" '
            f'patternUnits="userSpaceOnUse" x="{_n(x)}" y="{_n(y)}">'
            f'<rect width="{_SWATCH_TILE}" height="{_SWATCH_TILE}" fill="{one.colour}"/>'
            f'<rect x="{_n(tile)}" width="{_n(tile)}" height="{_n(tile)}" fill="{one.light_colour}"/>'
            f'<rect y="{_n(tile)}" width="{_n(tile)}" height="{_n(tile)}" fill="{one.light_colour}"/>'
            "</pattern></defs>"
        )
        swatch_y = y + (row - _SWATCH) / 2
        parts.append(
            f'<rect x="{_n(x)}" y="{_n(swatch_y)}" width="{_SWATCH}" height="{_SWATCH}" '
            f'rx="2" fill="url(#swatch{i})"/>'
        )
        parts.append(_text(one.label, x + _SWATCH + 4, y, _LEGEND, _FOREGROUND))
        x += width + 10
    return y + row


def _vertical_chart(parts: list[str], chart: ChartModel, top: float, inner: float) -> float | None:
    """Returns the bottom of the labels, or `None` where the ticks cannot be drawn, two of their
    labels read the same, or the labels are too wide.
    """
    ticks = _axis_ticks(chart)
    if not _drawable(ticks):
        return None
    labels = [
        f"{tick:.0f}" if chart.ordinal else _tick_text(tick, percent=chart.percent)
        for tick in ticks
    ]
    if len(set(labels)) < len(labels):
        return None
    gutter = max(_width(label, _TICK) for label in labels)
    if gutter > inner * _MAX_GUTTER:
        return None
    left = _PAD + gutter + _TICK_MARGIN
    right = _PAD + inner - _PLOT_MARGIN
    plot_top = top + _PLOT_MARGIN
    plot_bottom = top + _PLOT_HEIGHT - _TICK_MARGIN - _line(_TICK)
    scale, base = _axis_scale(chart, ticks, plot_bottom, plot_top)

    for tick, label in zip(ticks, labels, strict=True):
        at = scale(tick)
        parts.append(
            f'<line x1="{_n(left)}" x2="{_n(right)}" y1="{_n(at)}" y2="{_n(at)}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            _text(label, left - _TICK_MARGIN, at - _line(_TICK) / 2, _TICK, _FOREGROUND, "end")
        )

    count = len(chart.rows)
    if chart.kind == "line_chart":
        step = (right - left) / (count - 1) if count > 1 else 0.0
        centres = [left + i * step if count > 1 else (left + right) / 2 for i in range(count)]
        for one in chart.series:
            parts.extend(_line_path(chart.rows, one, centres, scale))
    else:
        band = (right - left) / max(count, 1)
        centres = [left + (i + 0.5) * band for i in range(count)]
        parts.extend(_vertical_bars(chart, centres, band, scale, base))

    names = [str(row[chart.x_key]) for row in chart.rows]
    label_top = plot_bottom + _TICK_MARGIN
    parts.extend(
        _text(names[i], centres[i], label_top, _TICK, _FOREGROUND, "middle")
        for i in _spaced(names, centres)
    )
    return top + _PLOT_HEIGHT


def _line_path(
    rows: Sequence[Mapping[str, Any]],
    series: PlottedSeries,
    xs: Sequence[float],
    scale: _Scale,
) -> list[str]:
    runs: list[list[tuple[float, float]]] = [[]]
    for row, x in zip(rows, xs, strict=True):
        value = row.get(series.key)
        if value is None:
            if runs[-1]:
                runs.append([])
        else:
            runs[-1].append((x, scale(value)))
    commands = [
        f"{'L' if i else 'M'}{_n(x)} {_n(y)}"
        for run in runs
        if len(run) > 1
        for i, (x, y) in enumerate(run)
    ]
    marks = [
        f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_DOT_RADIUS}" fill="{series.colour}"/>'
        for run in runs
        if len(run) == 1
        for x, y in run
    ]
    if commands:
        marks.insert(
            0,
            f'<path d="{" ".join(commands)}" fill="none" stroke="{series.colour}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>',
        )
    return marks


def _vertical_bars(
    chart: ChartModel, centres: Sequence[float], band: float, scale: _Scale, base: float
) -> list[str]:
    """Where the gaps would take the whole band, the bars touch, as in Recharts' `getBarSizeList`."""
    count = len(chart.series)
    offset = band * _BAR_CATEGORY_GAP
    room = band - 2 * offset
    gap = _BAR_GAP if room > _BAR_GAP * (count - 1) else 0.0
    size = (room - gap * (count - 1)) / count
    bars = []
    for row, centre in zip(chart.rows, centres, strict=True):
        x = centre - band / 2 + offset
        for one in chart.series:
            value = row.get(one.key)
            if value is not None:
                at = scale(value)
                bars.append(_bar(x, min(at, base), size, abs(base - at), one.colour))
            x += size + gap
    return bars


def _horizontal_bars(parts: list[str], chart: ChartModel, top: float, inner: float) -> float | None:
    """An entity-axis bar chart. It has no value ticks, as in the view, so a rank is written at the
    end of its bar. Returns the bottom, or `None` where the value span cannot be drawn.
    """
    ticks = _axis_ticks(chart)
    if not _drawable(ticks):
        return None
    names = [str(row[chart.x_key]) for row in chart.rows]
    gutter = min(max((_width(name, _TICK) for name in names), default=0), inner * _MAX_GUTTER)
    left = _PAD + gutter + _TICK_MARGIN
    right = _PAD + inner - _PLOT_MARGIN
    (one,) = chart.series
    ranks = [f"{row[one.key]:g}" if chart.ordinal and one.key in row else "" for row in chart.rows]
    if chart.ordinal:
        right -= max((_width(rank, _TICK) for rank in ranks), default=0) + _BAR_GAP
    plot_top = top + _PLOT_MARGIN
    band = (_PLOT_HEIGHT - _PLOT_MARGIN) / max(len(names), 1)
    scale, base = _axis_scale(chart, ticks, left, right)
    offset = band * _BAR_CATEGORY_GAP
    for i, (row, name, rank) in enumerate(zip(chart.rows, names, ranks, strict=True)):
        band_top = plot_top + i * band
        label = _truncate(name, _TICK, gutter)
        label_top = band_top + (band - _line(_TICK)) / 2
        parts.append(_text(label, left - _TICK_MARGIN, label_top, _TICK, _FOREGROUND, "end"))
        value = row.get(one.key)
        if value is not None:
            at = scale(value)
            parts.append(
                _bar(
                    min(at, base), band_top + offset, abs(at - base), band - 2 * offset, one.colour
                )
            )
            if rank:
                parts.append(_text(rank, at + _BAR_GAP, label_top, _TICK, _FOREGROUND))
    return top + _PLOT_HEIGHT


def _footer(parts: list[str], source_line: str, top: float, inner: float) -> float:
    logo_height = _LOGO_WIDTH * 22 / 58
    mark = _width("Built with", _BUILT_WITH) + 4 + _LOGO_WIDTH
    source = _truncate(source_line, _FOOTER, inner - mark - _GAP)
    parts.append(_text(source, _PAD, top, _FOOTER, _CAPTION))
    row = _line(_FOOTER)
    logo_x = _PAD + inner - _LOGO_WIDTH
    logo_y = top + (row - logo_height) / 2
    parts.append(
        _text(
            "Built with",
            logo_x - 4,
            logo_y + logo_height - _line(_BUILT_WITH),
            _BUILT_WITH,
            _CAPTION,
            "end",
        )
    )
    parts.append(
        DFO_LOGO.replace(
            "<svg ",
            f'<svg x="{_n(logo_x)}" y="{_n(logo_y)}" width="{_LOGO_WIDTH}" '
            f'height="{_n(logo_height)}" color="{_CAPTION}" ',
            1,
        )
    )
    return top + row


def _bar(x: float, y: float, width: float, height: float, colour: str) -> str:
    return (
        f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" '
        f'rx="{_BAR_RADIUS}" fill="{colour}"/>'
    )


type _Scale = Callable[[float], float]


def _values(chart: ChartModel) -> list[float]:
    return [
        row[one.key] for row in chart.rows for one in chart.series if row.get(one.key) is not None
    ]


def _scale(ticks: Sequence[float], start: float, end: float) -> _Scale:
    """Each term is halved, so that a span wider than the largest float stays finite."""
    low, high = ticks[0] / 2, ticks[-1] / 2

    def at(value: float) -> float:
        return start + (value / 2 - low) / (high - low) * (end - start)

    return at


def _axis_ticks(chart: ChartModel) -> list[float]:
    values, lower, upper = _values(chart), chart.axis_min, chart.axis_max
    if chart.ordinal:
        return _rank_ticks(values, lower, upper)
    return _value_ticks(values, lower=lower, upper=upper, percent=chart.percent)


def _rank_ticks(values: Sequence[float], lower: float | None, upper: float | None) -> list[float]:
    """Up to five whole ranks, from rank 1 to the last, or between the authored bounds."""
    first = max(1, math.ceil(lower or 1))
    last = max(first + 1, math.ceil(max(values, default=1))) if upper is None else math.floor(upper)
    steps = _TICK_COUNT - 1
    ticks = (round(first + (last - first) * i / steps) for i in range(_TICK_COUNT))
    return [float(tick) for tick in dict.fromkeys(ticks)]


def _axis_scale(
    chart: ChartModel, ticks: Sequence[float], start: float, end: float
) -> tuple[_Scale, float]:
    """The value scale, and where bars start. Ranks have the first tick at the head, and a bar chart
    of them has one place more than the last tick at the foot, so that its last rank still has a
    bar.
    """
    if chart.ordinal:
        foot = ticks[-1] + (chart.kind == "bar_chart")
        return _scale((ticks[0], foot), end, start), start
    scale = _scale(ticks, start, end)
    return scale, _baseline(ticks, scale)


def _drawable(ticks: Sequence[float]) -> bool:
    return math.isfinite(ticks[0]) and math.isfinite(ticks[-1]) and ticks[0] / 2 < ticks[-1] / 2


def _baseline(ticks: Sequence[float], scale: _Scale) -> float:
    return scale(min(max(0.0, ticks[0]), ticks[-1]))


def _value_ticks(
    values: Sequence[float],
    *,
    lower: float | None = None,
    upper: float | None = None,
    percent: bool = False,
) -> list[float]:
    if lower is None and upper is None:
        return _recharts_ticks(values)
    return _authored_ticks(values, lower, upper, percent=percent)


def _authored_ticks(
    values: Sequence[float], lower: float | None, upper: float | None, *, percent: bool = False
) -> list[float]:
    """The ticks of an axis with an authored bound, which is the axis's end exactly. An open side is
    a multiple of the step, past zero and every value.

    No two ticks may have the same label, so the step grows until all differ. Two authored ends that
    share a label come back alone, and `_vertical_chart` refuses them, as `_drawable` refuses bounds
    that are not finite or span nothing.
    """
    low = min([0.0, *values]) if lower is None else float(lower)
    high = max([0.0, *values]) if upper is None else float(upper)
    authored = lower is not None and upper is not None
    if not (math.isfinite(low) and math.isfinite(high)) or (authored and low >= high):
        return [low, high]
    with localcontext(prec=_PRECISION, rounding=ROUND_CEILING):
        low_at, high_at = Decimal(repr(low)), Decimal(repr(high))
        if low_at >= high_at:
            if upper is None:
                high_at = low_at + 1
            else:
                low_at = high_at - 1
        step = _format_step((high_at - low_at) / (_TICK_COUNT - 1), 0)
        while True:
            first = low_at if lower is not None else -math.ceil(-low_at / step) * step
            last = high_at if upper is not None else math.ceil(high_at / step) * step
            multiples = (
                i * step for i in range(math.ceil(first / step), math.floor(last / step) + 1)
            )
            between = [at for at in multiples if at - first >= step / 2 and last - at >= step / 2]
            ticks = [float(at) for at in (first, *between, last)]
            if not _drawable(ticks) or (authored and not between):
                return ticks
            if len({_tick_text(tick, percent=percent) for tick in ticks}) == len(ticks):
                return ticks
            step = _coarser(step)


def _coarser(step: Decimal) -> Decimal:
    power = Decimal(1).scaleb(step.adjusted())
    return next(power * times for times in (2, 5, 10) if power * times > step)


def _recharts_ticks(values: Sequence[float]) -> list[float]:
    """The ticks Recharts places for its default `[0, "auto"]` domain and five ticks. Quotients
    round up, so that the ticks cover every value. A tick past the largest float is infinite, and
    `_drawable` refuses it.
    """
    low = min([0.0, *values])
    high = max([0.0, *values])
    if low == high:
        high = 1.0
    with localcontext(prec=_PRECISION, rounding=ROUND_CEILING):
        low_at, high_at = Decimal(repr(low)), Decimal(repr(high))
        rough = (high_at - low_at) / (_TICK_COUNT - 1)
        correction = 0
        while True:
            step = _format_step(rough, correction)
            below = math.ceil(-low_at / step)
            above = math.ceil(high_at / step)
            spare = _TICK_COUNT - (below + above + 1)
            if spare >= 0:
                break
            correction += 1
        if high > 0:
            above += spare
        else:
            below += spare
        return [float((i - below) * step) for i in range(below + above + 1)]


def _format_step(rough: Decimal, correction: int) -> Decimal:
    """Recharts' `getFormatStep`."""
    digits = rough.adjusted() + 1
    power = Decimal(1).scaleb(digits)
    ratio_step = Decimal("0.1") if digits == 1 else Decimal("0.05")
    multiple = (rough / power / ratio_step).to_integral_value(rounding=ROUND_CEILING)
    return (multiple + correction) * ratio_step * power


def _tick_text(value: float, *, percent: bool = False) -> str:
    """`value` as `toLocaleString("en-US", {notation: "compact"})` writes it, the view's tick
    format. With `percent` it is a fraction. Prefab keeps a trailing ".0" there, which the image
    drops.
    """
    if percent:
        return f"{per_cent_text(value, places=2, grouped=False)}%"
    if value == 0:
        return "0"
    with localcontext(prec=_PRECISION):
        number = Decimal(repr(value))
        suffix = ""
        for power, letter in _COMPACT_STEPS:
            if abs(number).adjusted() >= power:
                number, suffix = number.scaleb(-power), letter
                break
        places = 0 if abs(number) >= 10 else 1 - number.adjusted()
        rounded = number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    text = f"{rounded:f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text}{suffix}"


def _spaced(labels: Sequence[str], centres: Sequence[float]) -> list[int]:
    """The labels to draw, by Recharts' `preserveEnd`: the last, then each earlier one that clears
    the one after it.
    """
    kept: list[int] = []
    edge = math.inf
    for i in reversed(range(len(labels))):
        half = _width(labels[i], _TICK) / 2
        if centres[i] + half + _MIN_TICK_GAP <= edge:
            kept.append(i)
            edge = centres[i] - half
    return kept[::-1]


def _text(
    content: str, x: float, top: float, style: _Type, fill: str, anchor: str = "start"
) -> str:
    """Placed as CSS places a line of text, with ascent and descent centred in the line height."""
    metrics = _metrics(style.weight)
    content_height = (metrics.ascent + metrics.descent) * style.size
    baseline = top + (_line(style) - content_height) / 2 + metrics.ascent * style.size
    spacing = f' letter-spacing="{_n(style.spacing * style.size)}"' if style.spacing else ""
    return (
        f'<text x="{_n(x)}" y="{_n(baseline)}" font-weight="{style.weight}" '
        f'font-size="{_n(style.size)}"{spacing} fill="{fill}" text-anchor="{anchor}">'
        f"{escape(_NOT_XML.sub('', content))}</text>"
    )


def _line(style: _Type) -> float:
    return style.size * style.line_height


def _wrap(text: str, style: _Type, width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if current and _width(candidate, style) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return [*lines, current] if current else lines


def _truncate(text: str, style: _Type, width: float) -> str:
    ends = list(itertools.accumulate(_width(char, style) for char in text))
    if not ends or ends[-1] <= width:
        return text
    cut = bisect.bisect_right(ends, width - _width("…", style))
    return f"{text[:cut].rstrip()}…"


def _width(text: str, style: _Type) -> float:
    metrics = _metrics(style.weight)
    ems = sum(metrics.advances.get(ord(char), metrics.missing) for char in text)
    return (ems + style.spacing * len(text)) * style.size


@dataclass(frozen=True, slots=True)
class _Metrics:
    advances: dict[int, float]
    missing: float
    ascent: float
    descent: float


@functools.cache
def _metrics(weight: int) -> _Metrics:
    font = TTFont(FONTS_DIR / "outfit" / _OUTFIT[weight])
    # fontTools sets a table's fields as it decompiles it, so its classes declare none for a type
    # checker.
    units = font["head"].unitsPerEm  # ty: ignore[missing-attribute]
    widths = font["hmtx"]
    cmap = font.getBestCmap()
    assert cmap is not None, f"{_OUTFIT[weight]} has no Unicode character map"
    return _Metrics(
        advances={code: widths[name][0] / units for code, name in cmap.items()},
        missing=widths[".notdef"][0] / units,
        ascent=font["hhea"].ascent / units,
        descent=-font["hhea"].descent / units,
    )


def _n(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")
