"""Each columnar pass over a stored frame must decide as its row form (`row_binding`) does."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pytest
from analysis_mcp.opspec.units import coordinate_text
from dfo_frame_grammar import Frame, UnitCell
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import FrameColumns, count_series, kept_points, series_bound
from harness.cards.charts.facts import latest_window
from harness.cards.charts.reply_figures import DrawnSeries, Point, drawn_series
from harness.tools import charts
from testkit.harness.chart_limits import LIMITS

from ...support.cards import row_binding

FIXTURES = Path(__file__).parents[2] / "fixtures"

_PROVIDER, _RECIPIENT = "financingProvider", "financingRecipient"
_KIND, _TYPE = "financingProvider_party_kind", "financingRecipient_type"
_ROLES = [_PROVIDER, _RECIPIENT, _KIND, _TYPE]
_UNITS = [
    {"ref": "dcid:USDollar", "request": None, "composed": None},
    {"ref": "dcid:EUR", "request": None, "composed": None},
    {"ref": None, "request": {"currency": "USD", "prices": "constant", "base_year": 2021}},
    {"ref": None, "request": {"currency": "USD", "prices": "constant", "base_year": 2022}},
    {"ref": None, "composed": '{"denominator":"dcid:Person","numerator":"dcid:USDollar"}'},
    None,
]
_SCHEMA = Frame.build(
    role_keys=_ROLES,
    rows=[
        {
            "stat_var": "dcid:A",
            **dict.fromkeys(_ROLES, "x"),
            "time_period": "2020",
            "value": 1.0,
            "unit": "dcid:USDollar",
        }
    ],
)


def _frame(rng: random.Random) -> Frame:
    """Cells repeat, collide and go missing as a stored frame's can, with tied values, signed zeros
    and NaN.
    """
    ranked = rng.random() < 0.4
    count = rng.randrange(0, 90)
    providers = [f"donor/{index}" for index in range(rng.randrange(1, 30 if ranked else 9))]
    recipients = [f"country/C{index}" for index in range(rng.randrange(1, 4))]
    periods = [str(year) for year in range(2018, 2018 + rng.randrange(1, 7))]
    if rng.random() < 0.2:
        periods += ["2020-01", "2019/2021"]
    values = [1.0, 2.0, 2.5, 0.0, -0.0, 7.25, float("nan")]

    def pick(choices: list[Any], missing: float = 0.0) -> Any:
        return None if rng.random() < missing else rng.choice(choices)

    methods = ["OECD", "est"][: 1 if ranked and rng.random() < 0.7 else 2]
    pairs = [(pick(providers, 0.05), pick(periods)) for _ in range(count)]
    if ranked:
        values = [*values, *(float(number) for number in range(40))]
        product = [(provider, period) for provider in providers for period in periods]
        pairs = rng.sample(product, min(count, len(product)))
        count = len(pairs)
    columns = {
        "stat_var": [pick(["dcid:A", "dcid:B"][: 1 if ranked else 2]) for _ in range(count)],
        _PROVIDER: [provider for provider, _ in pairs],
        _KIND: [pick(["party", "total", "unallocated"], 0.3) for _ in range(count)],
        _RECIPIENT: [pick(recipients[: 1 if ranked else 3], 0.05) for _ in range(count)],
        _TYPE: [pick(["Country", "Region", "UNTYPED"], 0.3) for _ in range(count)],
        "time_period": [period for _, period in pairs],
        "value": [pick(values, 0.15) for _ in range(count)],
        "unit": [
            pick(_UNITS[: 1 if ranked else rng.randrange(1, len(_UNITS) + 1)]) for _ in range(count)
        ],
        "measurementMethod": [pick(methods, 0.0 if ranked else 0.5) for _ in range(count)],
        "provenance": [None] * count,
        "status": [None] * count,
    }
    schema = _SCHEMA.table.schema
    table = pa.table(
        {name: pa.array(cells, schema.field(name).type) for name, cells in columns.items()},
        schema=schema,
    )
    return Frame.from_table(columns=_SCHEMA.columns, table=table)


def _held(frame: Frame, *, rank_positions: bool = False) -> Any:
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=rank_positions)


def _texts(frame: Frame, name: str) -> list[Any]:
    index = frame.columns.index(name)
    return list(
        dict.fromkeys(coordinate_text(cast("UnitCell | None", row[index])) for row in frame.rows)
    )


def _select(rng: random.Random, frame: Frame) -> dict[str, Any]:
    names = [*frame.columns[:5], "unit", "measurementMethod", "time_period", "donor"]
    select: dict[str, Any] = {}
    for name in rng.sample(names, rng.randrange(0, 4)):
        held = _texts(frame, name) if name in frame.columns else []
        choices = [*held, "elsewhere", None]
        if rng.random() < 0.5:
            select[name] = rng.choice(choices)
        else:
            select[name] = rng.sample(choices, rng.randrange(1, len(choices) + 1))
    return select


def _view(rng: random.Random) -> dict[str, Any]:
    dimensions = [
        {"name": name, "plural": True}
        for name in ("stat_var", _PROVIDER, _KIND, _RECIPIENT, _TYPE)
        if name not in (_KIND, _TYPE) or rng.random() < 0.5
    ]
    dimensions += [
        {"name": name, "plural": rng.choice([True, False])}
        for name in ("measurementMethod", "unit")
        if rng.random() < 0.5
    ]
    coverage = rng.choice([[], ["2018", "2023"], ["2018-01", "2023-12"]])
    return {"dimensions": dimensions, "coverage": coverage}


def _drawn(rng: random.Random, frame: Frame) -> list[DrawnSeries]:
    rows = [dict(zip(frame.columns, row, strict=True)) for row in frame.rows]
    series = []
    for provider in dict.fromkeys(row[_PROVIDER] for row in rows):
        held = [
            (str(row["time_period"]), cast(float, row["value"]))
            for row in rows
            if row[_PROVIDER] == provider and row["value"] is not None
        ][: rng.randrange(1, 4)]
        shift = 1.0 if rng.random() < 0.2 else 0.0
        # The platform writes a whole value as an integer.
        whole = rng.random() < 0.3
        points: list[Point] = [
            (
                period,
                int(value + shift) if whole and (value + shift).is_integer() else value + shift,
            )
            for period, value in held
        ]
        if rng.random() < 0.1:
            points.insert(0, (None, 1.0))
        coordinates = {_PROVIDER: str(provider)} if rng.random() < 0.1 else None
        series.append(
            DrawnSeries(
                id=None,
                label=str(provider),
                unit=None,
                points=tuple(points),
                coordinates=coordinates,
            )
        )
    if series and rng.random() < 0.3:
        series.append(series[0])
    return series


@pytest.mark.parametrize("seed", range(300))
def test_the_columnar_passes_decide_as_the_row_passes(seed: int) -> None:
    rng = random.Random(seed)
    frame = _frame(rng)
    held = _held(frame)
    selects = [_select(rng, frame) for _ in range(4)]

    assert frame_rows.covering_selects(held, selects=selects) == (
        row_binding.covering_selects(held, selects=selects)
    )
    # Member order matters: the order the rows first name them.
    assert json.dumps(frame_rows.role_cells(held)) == (json.dumps(row_binding.role_cells(held)))
    for select in selects:
        view = _view(rng)
        assert frame_rows.drawn_period(held, select=select, view=view) == (
            row_binding.drawn_period(held, select=select, view=view)
        )
        for dimension in (_PROVIDER, _RECIPIENT, "stat_var", "measurementMethod"):
            arguments = {
                "type_": rng.choice(["line_chart", "bar_chart", "table"]),
                "select": select,
                "dimension": dimension,
                "view": _view(rng),
                "kinds": rng.choice([None, {}, {"donor/1": "party", "country/C0": "Country"}]),
                "limits": LIMITS,
                "periods": rng.choice([None, 1, 120, 2_400]),
                "kept": rng.choice([None, {}, latest_window(3)]),
            }
            for ranked in (held, _held(frame, rank_positions=True)):
                assert frame_rows.plan_cut(ranked, **arguments) == (
                    row_binding.plan_cut(ranked, **arguments)
                )
    series = _drawn(rng, frame)
    placing = {"series": series, "select": rng.choice(selects), "view": _view(rng)}
    assert charts._coordinate_rows(held, **placing) == (
        row_binding.coordinate_rows(held, **placing)
    )


@pytest.mark.parametrize(
    ("column", "cells"),
    [
        ("reporting_organisation", ("org/North", "org/South")),
        ("measurementMethod", ("dcid:Estimate", "dcid:Observation")),
    ],
)
def test_a_drawn_series_is_placed_across_cells_that_key_no_series(
    column: str, cells: tuple[str, str]
) -> None:
    """dfo-apis folds a column the view lists no dimension for, or an unbound facet, into one
    series.
    """
    rows = [
        {
            "stat_var": "dcid:ODA",
            _RECIPIENT: f"country/C{number}",
            "time_period": period,
            "value": float(number * 10 + index),
            column: cell,
        }
        for number in range(3)
        for index, (period, cell) in enumerate(zip(("2023", "2024"), cells, strict=True))
    ]
    held = _held(Frame.build(role_keys=[_RECIPIENT], rows=rows))
    view = {
        "dimensions": [{"name": name} for name in ("stat_var", _RECIPIENT, "measurementMethod")]
    }
    series = [DrawnSeries(id=None, label="C1", unit=None, points=(("2023", 10.0), ("2024", 11.0)))]

    placed = charts._coordinate_rows(held, series=series, select={}, view=view)

    assert [one.coordinates for one in placed] == [
        {"stat_var": "dcid:ODA", _RECIPIENT: "country/C1"}
    ]


def test_the_row_kept_points_count_a_span_frame_as_the_columnar_do() -> None:
    """dfo-apis lists one period for the span."""
    rows = [
        {
            "stat_var": "dcid:X",
            _RECIPIENT: f"country/C{number}",
            "time_period": "2018/2022",
            "value": 1.0,
        }
        for number in range(3)
    ]
    view = {
        "dimensions": [{"name": "stat_var"}, {"name": _RECIPIENT}],
        "period_grain": "year",
        "coverage": ["2018/2022", "2018/2022"],
        "selects_per_period": True,
    }
    frame = FrameColumns(Frame.build(role_keys=[_RECIPIENT], rows=rows))
    select = {"stat_var": "dcid:X"}

    columnar = kept_points(frame, select=select, view=view, window={}, by=_RECIPIENT)

    assert columnar == dict.fromkeys((row[_RECIPIENT] for row in rows), 1)
    assert row_binding.kept_points(rows, select=select, view=view, window={}, by=_RECIPIENT) == (
        columnar
    )


def test_the_columnar_coordinates_place_the_recorded_bar_of_24_donors() -> None:
    """The chart's summary places twelve of the 24 donors, and a second recipient has the same
    values.
    """
    drawn = json.loads((FIXTURES / "cards" / "drawn_bar_of_24_donors.json").read_text())
    component = {key: drawn[key] for key in ("type", "title", "series")}
    series = drawn_series(component, {"series": drawn["summary_series"][:12]})
    unplaced = [one for one in series if one.coordinates is None]
    rows = [
        {
            "stat_var": "dcid:ODA",
            **dict.fromkeys(_ROLES, "x"),
            _PROVIDER: f"donor/{index:02d}",
            _RECIPIENT: recipient,
            "time_period": point["period"],
            "value": float(point["value"]),
            "unit": "dcid:USDollar",
        }
        for index, entry in enumerate(drawn["series"])
        for point in entry["points"]
        for recipient in (["country/MWI", "country/ZMB"] if index % 5 == 0 else ["country/MWI"])
    ]
    held = _held(Frame.build(role_keys=_ROLES, rows=rows))

    placing = {
        "series": series,
        "select": {},
        "view": {"dimensions": [{"name": name} for name in ("stat_var", *_ROLES, "unit")]},
    }
    placed = charts._coordinate_rows(held, **placing)

    assert placed == row_binding.coordinate_rows(held, **placing)
    assert unplaced
    assert sum(one.coordinates is not None for one in placed) > len(series) - len(unplaced)


def _described(frame: Frame) -> dict[str, Any]:
    """dfo-apis describes a dimension with nulls left out of `total_count` but counted in `plural`."""
    rows = [dict(zip(frame.columns, row, strict=True)) for row in frame.rows]
    names = [
        name
        for name in frame.columns
        if name not in {"time_period", "value", "status", "reporting_organisation"}
    ]
    cells = {name: {coordinate_text(row[name]) for row in rows} for name in names}
    return {
        "dimensions": [
            {
                "name": name,
                "values": [],
                "plural": len(cells[name]) > 1,
                "total_count": len(cells[name] - {None}),
            }
            for name in names
        ],
        "series_count": len({tuple(coordinate_text(row[name]) for name in names) for row in rows}),
    }


@pytest.mark.parametrize("seed", range(300))
def test_the_read_skip_bound_is_never_below_the_count(seed: int) -> None:
    """A bound below the count would let a chart over a limit through unread."""
    rng = random.Random(seed)
    frame = _frame(rng)
    view = _described(frame)
    held = FrameColumns(frame)
    for select in [_select(rng, frame) for _ in range(6)]:
        counted = count_series(held, select=select, view=view).series
        assert series_bound(select=select, view=view) >= counted, select
