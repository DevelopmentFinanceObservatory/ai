"""Frame builders for tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dfo_frame_grammar import UNIT_COLUMN, Frame, unit_cells, unit_codes


def stated_rows(frame: Frame, *, roles: Sequence[str]) -> dict[str, Any]:
    column = frame.table.column(UNIT_COLUMN)
    cells = unit_cells(column, unit_codes(column))
    unit = cells[0] if len(cells) == 1 else None
    return {
        "preview": [
            {
                "value": row["value"],
                "period": row["time_period"],
                **{role: row[role] for role in roles},
            }
            for row in frame.table.slice(0, 5).to_pylist()
        ],
        "dimensions": [{"name": role} for role in roles],
        **({"unit": {"ref": unit}} if isinstance(unit, str) else {}),
    }


def mixed_unit_frame(*, with_provenance: bool = False) -> Frame:
    """Three rows with every shape the frame codec's unit column has to tell apart: `unit=None`, a
    bare unit ref, and a converted `UnitRequest` unit.
    """
    last_row_provenance = (
        {"measurementMethod": "dcid:M1", "provenance": "dcid:P1"} if with_provenance else {}
    )
    return Frame.build(
        role_keys=["reporter", "recipient"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "recipient": "dcid:BGD",
                "time_period": "2020",
                "value": 100.5,
                "unit": None,
            },
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:GBR",
                "recipient": "dcid:HTI",
                "time_period": "2020",
                "value": 200.25,
                "unit": "dcid:USDollar",
            },
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:FRA",
                "recipient": "dcid:BGD",
                "time_period": "2021",
                "value": 300.75,
                "unit": {"currency": "USD", "prices": "constant", "base_year": 2015},
                **last_row_provenance,
            },
        ],
    )
