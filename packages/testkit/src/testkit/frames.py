"""Frame builders for tests."""

from __future__ import annotations

from dfo_frame_grammar import Frame


def mixed_unit_frame(*, with_provenance: bool = False) -> Frame:
    """Three rows over two role columns (`reporter`, `recipient`), one with
    `unit=None`, one with a bare unit ref, one with a converted `UnitRequest`
    unit: every shape the frame codec's unit column has to tell apart.

    `with_provenance` adds `measurementMethod` and `provenance` to the last row.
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
