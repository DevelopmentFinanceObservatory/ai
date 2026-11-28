"""The passes `make_charts` runs over a stored frame read it column by column
(`harness.chart_binding.FrameColumns`). Each must decide as its row form
(`row_binding`) decides: the covering select, the kinds read, the drawn
period, the cut and the coordinates, over seeded frames holding every cell
form a stored frame holds, over the recorded bar chart of 24 donors, and on
every call the `make_charts` tests of `test_orchestrator_tools` make."""

from __future__ import annotations

import inspect
import itertools
import json
import random
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pytest
from analysis_mcp.coordinates import coordinate_text
from dfo_frame_grammar import Frame, UnitCell
from harness import orchestrator_tools
from harness.chart_binding import FrameColumns
from harness.reply_figures import DrawnSeries, Point, drawn_series

from . import row_binding
from . import test_orchestrator_tools as tools_tests

FIXTURES = Path(__file__).parent / "fixtures"

_PROVIDER, _RECIPIENT = "financingProvider", "financingRecipient"
_KIND, _TYPE = "financingProvider_party_kind", "financingRecipient_type"
_ROLES = [_PROVIDER, _RECIPIENT, _KIND, _TYPE]
# Every form a stored `unit` cell takes: a ref, two converted units, a composed
# unit and none.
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
    """A frame of up to 90 rows whose cells repeat, collide and go missing as a
    stored frame's can: null roles, kind and type cells, values and units,
    two rows of one series at one period, tied values, signed zeros and NaN.
    Some frames vary only by provider, period and method, so a cut ranks them."""
    # A ranked frame holds one row a provider and period, so a cut can rank it.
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
    return orchestrator_tools._FrameRows(frame=FrameColumns(frame), rank_positions=rank_positions)


def _texts(frame: Frame, name: str) -> list[Any]:
    """The distinct cells of `name` as a select spells them."""
    index = frame.columns.index(name)
    return list(
        dict.fromkeys(coordinate_text(cast("UnitCell | None", row[index])) for row in frame.rows)
    )


def _select(rng: random.Random, frame: Frame) -> dict[str, Any]:
    """A select binding up to three names, the frame's own or one it lacks, to
    one value or a list, of cells the frame holds, cells it does not hold, or
    none."""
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
        {"name": name, "plural": rng.choice([True, False])}
        for name in ("measurementMethod", "unit")
        if rng.random() < 0.5
    ]
    coverage = rng.choice([[], ["2018", "2023"], ["2018-01", "2023-12"]])
    return {"dimensions": dimensions, "coverage": coverage}


def _drawn(rng: random.Random, frame: Frame) -> list[DrawnSeries]:
    """Drawn series a card may hold for `frame`: each a provider's points at
    the frame's values, some moved off them, some written as integers, some
    with no period, some already placed, and two that draw one series."""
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

    assert orchestrator_tools._covering_selects(held, selects=selects) == (
        row_binding.covering_selects(held, selects=selects)
    )
    # The kinds read keeps its members in the order the rows first name them.
    assert json.dumps(orchestrator_tools._role_cells(held)) == (
        json.dumps(row_binding.role_cells(held))
    )
    for select in selects:
        assert orchestrator_tools._drawn_period(held, select=select) == (
            row_binding.drawn_period(held, select=select)
        )
        for dimension in (_PROVIDER, _RECIPIENT, "stat_var", "measurementMethod"):
            arguments = {
                "type_": rng.choice(["line_chart", "bar_chart", "table"]),
                "select": select,
                "dimension": dimension,
                "view": _view(rng),
                "kinds": rng.choice([None, {}, {"donor/1": "party", "country/C0": "Country"}]),
            }
            for ranked in (held, _held(frame, rank_positions=True)):
                assert orchestrator_tools._plan_cut(ranked, **arguments) == (
                    row_binding.plan_cut(ranked, **arguments)
                )
    series = _drawn(rng, frame)
    assert orchestrator_tools._coordinate_rows(held, series=series) == (
        row_binding.coordinate_rows(held, series=series)
    )


def test_the_columnar_coordinates_place_the_recorded_bar_of_24_donors() -> None:
    """The recorded bar chart of the 24 largest donors to Malawi, whose
    summary places twelve, drawn from a frame of its points beside a second
    recipient's at the same values. Each drawn series is placed as the row
    form places it."""
    drawn = json.loads((FIXTURES / "drawn_bar_of_24_donors.json").read_text())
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

    placed = orchestrator_tools._coordinate_rows(held, series=series)

    assert placed == row_binding.coordinate_rows(held, series=series)
    assert unplaced
    assert sum(one.coordinates is not None for one in placed) > len(series) - len(unplaced)


# The `make_charts` tests whose charts run the passes over a stored frame.
_CHART_TESTS = [
    "test_a_chart_over_its_limit_ends_cut_or_refused",
    "test_make_charts_cuts_a_chart_the_platform_refuses_over_its_limit",
    "test_make_charts_cuts_a_select_over_the_cap_at_one_period",
    "test_a_cut_cards_figures_cover_every_bar_it_draws",
    "test_make_charts_pins_a_cut_bar_chart_to_the_period_it_ranked_at",
    "test_make_charts_writes_the_period_a_card_shows_into_its_title",
    "test_make_charts_refuses_a_cut_whose_members_share_no_period",
    "test_make_charts_binds_an_empty_select_only_to_a_dimension_naming_every_series",
    "test_a_named_series_is_placed_by_the_rows_of_the_frame_the_card_draws",
    "test_make_charts_reads_a_frames_kinds_once_a_turn",
    "test_make_charts_orders_by_value_without_reading_the_frame",
    "test_make_charts_names_every_series_of_a_quotient_with_a_composed_unit",
    "test_make_charts_reads_a_derived_frame_once_a_call",
]


def _parameter_sets(test: Callable[..., Any]) -> Iterator[dict[str, Any]]:
    """Every set of arguments `test`'s `parametrize` marks give it."""
    axes = []
    for mark in getattr(test, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        names, values = mark.args[0], mark.args[1]
        names = [name.strip() for name in names.split(",")] if isinstance(names, str) else names
        rows = [getattr(value, "values", value if len(names) > 1 else (value,)) for value in values]
        axes.append([dict(zip(names, row, strict=True)) for row in rows])
    for combination in itertools.product(*axes):
        yield {name: value for axis in combination for name, value in axis.items()}


def _checked(name: str, checks: Counter[str]) -> Callable[..., Any]:
    """The pass `name` of `harness.orchestrator_tools`, failing where its
    result differs from its row form's."""
    columnar, rows = getattr(orchestrator_tools, name), row_binding.PASSES[name]

    def both(held: Any, **arguments: Any) -> Any:
        got = columnar(held, **arguments)
        assert json.dumps(got, default=repr) == json.dumps(rows(held, **arguments), default=repr), (
            name
        )
        checks[name] += 1
        return got

    return both


async def test_every_make_charts_pass_decides_as_its_row_form() -> None:
    """Each `make_charts` test of `_CHART_TESTS`, run with every pass checked
    against its row form, passes, and every pass is checked."""
    checks: Counter[str] = Counter()
    for name in _CHART_TESTS:
        test = getattr(tools_tests, name)
        takes_patch = "monkeypatch" in inspect.signature(test).parameters
        for arguments in _parameter_sets(test):
            with pytest.MonkeyPatch.context() as patch:
                for pass_name in row_binding.PASSES:
                    patch.setattr(orchestrator_tools, pass_name, _checked(pass_name, checks))
                await (test(patch, **arguments) if takes_patch else test(**arguments))
    assert set(checks) == set(row_binding.PASSES), checks
