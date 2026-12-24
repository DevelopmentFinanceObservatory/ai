"""What a step leaves out, found from the rows it reads and the rows of its result."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pyarrow as pa
import pytest
from analysis_mcp.derive.answer import answer_of
from analysis_mcp.derive.compile import Derive, SourceFrame, VerbStep, compile_derive
from analysis_mcp.derive.gaps import find_gaps
from analysis_mcp.derive.lines import Lines
from analysis_mcp.derive.refusals import CallWords
from analysis_mcp.derive.sources import Source
from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
)
from common.apis.derive import DerivedRows, DerivedVersion
from common.materialisation.frame_ref import FrameRef
from dfo_frame_grammar import Frame

_FRAME = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "a" * 32}
_DONOR, _RECIPIENT = "financingProvider", "financingRecipient"


def _version(**facts: Any) -> DerivedVersion:
    return DerivedVersion(
        dataset_id="spec_" + "b" * 32,
        version_id="cv_" + "b" * 32,
        inputs=(),
        warnings=(),
        members_left_out=(),
        resolved_periods=None,
        facts={"rows_sha256": "c" * 64, **facts},
    )


def _table(*rows: tuple[str, str, str]) -> pa.Table:
    """Rows of a donor, a recipient and a period."""
    names = [_DONOR, _RECIPIENT, "time_period"]
    return pa.table(
        {name: list(column) for name, column in zip(names, zip(*rows, strict=True), strict=True)}
    )


_DATA = _table(
    ("A", "KEN", "2019"),
    ("A", "KEN", "2021"),
    ("B", "KEN", "2019"),
    ("B", "KEN", "2020"),
    ("B", "KEN", "2021"),
    ("C", "KEN", "2020"),
    ("C", "KEN", "2021"),
)


def _gaps(op_spec: Any, result: pa.Table) -> list[str]:
    found = find_gaps(op_spec, _version(), result, inputs={"frame_ref": _DATA})
    return [gap.text for gap in found]


def test_a_growth_tells_a_member_with_no_value_from_one_with_no_base() -> None:
    op_spec = GrowthOpSpec(
        frame_ref=_FRAME, entity_by=[_DONOR], window_start="2019", window_end="2021"
    )

    absent, based = _gaps(op_spec, _table(("A", "KEN", "2019/2021")))

    assert absent.startswith("For 1 of 3 members")
    assert "2019 or 2021 has no value: C." in absent
    assert based.startswith("For 1 of 3 members")
    assert "zero or the values change sign: B." in based


def test_a_rank_names_the_members_with_fewer_years() -> None:
    op_spec = RankOpSpec(
        frame_ref=_FRAME,
        rank_by=[_DONOR],
        aggregation="sum",
        window_start="2019",
        window_end="2021",
    )

    [short] = _gaps(op_spec, _table(("B", "KEN", "2019/2021"), ("A", "KEN", "2019/2021")))

    assert short.startswith("2 of 3 members have values for fewer than the 3 years")
    assert short.endswith("A and C.")


def test_an_aggregate_counts_the_combinations_with_no_data() -> None:
    op_spec = AggregateOpSpec(frame_ref=_FRAME, aggregation="sum", group_by=[_DONOR, "time_period"])

    assert _gaps(op_spec, _DATA) == ["2 of 9 combinations have no data."]


def test_a_ratio_names_the_members_and_years_it_has_no_row_for() -> None:
    op_spec = QuotientOfOpSpec(
        frame_ref=_FRAME, numerator_by=[_DONOR], numerator_entity={"destination": "KEN"}
    )

    missing, alone = _gaps(op_spec, _table(("A", "KEN", "2019"), ("B", "KEN", "2019")))

    assert missing == "The result leaves out 1 member of the numerator: C."
    assert alone.startswith("The numerator alone has data for some years of A and B.")
    assert "those 3 rows" in alone


@pytest.mark.parametrize("listed", [True, False], ids=["rows", "series"])
def test_rows_of_several_units_print_with_their_unit(listed: bool) -> None:
    ref = FrameRef(**_FRAME)
    op_spec = FilterOpSpec(
        frame_ref=_FRAME,
        predicates=[{"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 1}],
    )
    years = ["2020"] if listed else [str(year) for year in range(1960, 2020)]
    units = {"country/KEN": "CurrencyKES", "country/GHA": "SomeLocalUnit"}
    frame = Frame.build(
        role_keys=[_RECIPIENT],
        rows=[
            {
                "stat_var": "dcid:S",
                _RECIPIENT: code,
                "time_period": year,
                "value": 200.0,
                "unit": unit,
            }
            for code, unit in units.items()
            for year in years
        ],
    )
    lines = Lines(keys=frozenset({"recipient"}))
    source = Source(
        frame=SourceFrame(dataset_id=ref.spec_id, version_id=ref.content_version, lines=lines),
        columns={"recipient": _RECIPIENT},
    )
    result = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)
    derive = compile_derive(
        [VerbStep(ref=result, op_spec=op_spec)],
        frames={(ref.spec_id, ref.content_version): source.frame},
        result=result,
    )
    assert isinstance(derive, Derive)

    def series(code: str, unit: str) -> Mapping[str, Any]:
        first, last = ({"period": years[index], "value": 200.0} for index in (0, -1))
        point = {"first": first, "latest": last, "lowest": first, "highest": last}
        return {"label": code, "unit": unit, **point}

    answer = answer_of(
        _version(series=[series(*pair) for pair in units.items()], series_total=2),
        DerivedRows(
            frame=frame,
            columns=tuple(frame.columns),
            keys=(_RECIPIENT,),
            units=tuple(units.values()),
        ),
        words=CallWords(op_spec=op_spec, derive=derive, sources={"frame_ref": source}),
    )

    lines_of = {
        code: line for line in answer.digest().splitlines() for code in units if code in line
    }
    assert "SomeLocalUnit" in lines_of["country/GHA"]
    assert "SomeLocalUnit" not in lines_of["country/KEN"]
