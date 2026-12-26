"""`harness.cards.frames.derived`: how the harness reads a frame dfo-apis' runner stored."""

from __future__ import annotations

import io
import logging
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rfc8785
from common.materialisation.frame_ref import FrameRef
from dfo_frame_grammar import ComposedUnit, StatVarPart, unit_cell_to_json
from harness.cards.charts import rows as frame_rows
from harness.cards.frames.derived import (
    DerivedFile,
    PlanRanking,
    holds_rank_positions,
    plan_ranking,
)

_ROOT = {"root": 0}


def _step(verb: str, child: dict[str, Any] = _ROOT, **parameters: Any) -> dict[str, Any]:
    return {"op_spec": {"verb": verb, "parameters": parameters}, "inputs": {"frame_ref": child}}


@pytest.mark.parametrize(
    ("tree", "positions"),
    [
        (_step("rank", per_period=True), True),
        (_step("rank", per_period=True, limit=3), False),
        (_step("rank", per_period=False), False),
        (_step("growth", _step("rank", per_period=True), change="absolute"), True),
        (_step("aggregate", group_by=["donor"]), False),
    ],
    ids=["per-period", "limited", "collapsed", "under-a-growth", "no-rank"],
)
def test_a_per_period_rank_with_no_limit_anywhere_in_the_tree_holds_positions(
    tree: dict[str, Any], positions: bool
) -> None:
    assert holds_rank_positions(tree) is positions


def _framed(name: str, verb: str, *inputs: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    """A step over `inputs`, whose result is stored under a pair of the hex digit `name`."""
    slots = ("frame_ref", "denominator_frame_ref" if verb == "share_of" else "right_frame_ref")
    return {
        "frame": {"spec_id": f"ops_{name * 32}", "content_version": f"ocv_{name * 32}"},
        "op_spec": {"verb": verb, "parameters": parameters},
        "inputs": dict(zip(slots, inputs, strict=False)),
    }


_LOWEST = _framed("a", "rank", _ROOT, rank_by=["donor"], ascending=True)
_OTHER = _framed("b", "rank", _ROOT, rank_by=["donor"])
_BY_DONOR = {"join_keys": ["donor"]}


@pytest.mark.parametrize(
    ("tree", "column"),
    [
        pytest.param(_LOWEST, "donor", id="itself"),
        pytest.param(_framed("c", "join", _LOWEST, _ROOT, **_BY_DONOR), "donor", id="joined"),
        pytest.param(
            _framed(
                "c", "join", _ROOT, _LOWEST, join_keys=["place"], right_keys={"place": "donor"}
            ),
            "place",
            id="joined-under-the-left-name",
        ),
        pytest.param(
            _framed("c", "join", _LOWEST, _LOWEST, **_BY_DONOR), "donor", id="one-read-twice"
        ),
        pytest.param(_framed("c", "join", _LOWEST, _OTHER, **_BY_DONOR), None, id="two"),
        pytest.param(_framed("c", "aggregate", _LOWEST, group_by=["year"]), None, id="dropped"),
        pytest.param(_framed("c", "share_of", _ROOT, _LOWEST), None, id="pooled-denominator"),
        pytest.param(
            _framed("c", "rank", _ROOT, rank_by=["donor"], partition_by=["sector"]),
            None,
            id="partitioned",
        ),
        pytest.param(
            _framed("c", "rank", _ROOT, rank_by=["donor"], per_period=True, limit=3),
            None,
            id="per-period",
        ),
        pytest.param(_framed("c", "growth", _ROOT, entity_by=["donor"]), None, id="none"),
    ],
)
def test_a_frame_follows_the_one_ranking_whose_members_it_still_keys(
    tree: dict[str, Any], column: str | None
) -> None:
    expected = column and PlanRanking(
        column=column,
        direction="ascending",
        ranked_frame=FrameRef(spec_id="ops_" + "a" * 32, content_version="ocv_" + "a" * 32),
        ranked_column="donor",
    )

    assert plan_ranking(tree) == expected


_PER_CAPITA = ComposedUnit(numerator="dcid:USDollar", denominator="dcid:Person")
_PER_PERSON_COUNTED = ComposedUnit(
    numerator="dcid:USDollar", denominator=StatVarPart(stat_var="dcid:Count_Person")
)


def _quotient_file(units: list[str]) -> DerivedFile:
    """A `quotient_of` result as the runner writes it: one row per unit, each unit
    cell as text, a composed unit as the JCS text of its object
    (`materialise.formats._cell_text` in dfo-apis)."""
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:Amount_Aid_PerCapita"] * len(units)),
            "observationAbout": pa.array([f"country/C{index}" for index in range(len(units))]),
            "time_period": pa.array(["2022"] * len(units)),
            "value": pa.array([12.5] * len(units)),
            "unit": pa.array(units),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return DerivedFile(data=buf.getvalue(), num_rows=len(units), rank_positions=False)


def test_a_quotient_file_decodes_its_composed_units() -> None:
    texts = [
        rfc8785.dumps(unit_cell_to_json(unit)).decode()
        for unit in (_PER_CAPITA, _PER_PERSON_COUNTED)
    ]

    frame = _quotient_file(texts).frame()
    rows = [dict(zip(frame.columns, row, strict=True)) for row in frame.rows]

    assert [row["unit"] for row in rows] == [_PER_CAPITA, _PER_PERSON_COUNTED]


async def test_a_derived_file_that_does_not_decode_is_logged_with_its_frame_pair(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """make_charts leaves its select as written for an undecodable frame, and logs
    the failure as an error naming the frame."""
    ref = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "b" * 32}

    async def malformed(_: Any) -> DerivedFile:
        return _quotient_file(['{"numerator":"dcid:USDollar"}'])

    monkeypatch.setattr(frame_rows, "derived_file", malformed)

    with caplog.at_level(logging.ERROR, logger=frame_rows.logger.name):
        outcome = await frame_rows.frame_work(ref, lambda held: held.frame.num_rows)

    assert outcome is None
    [record] = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert record.args == (ref["spec_id"], ref["content_version"])
    assert record.exc_info is not None
