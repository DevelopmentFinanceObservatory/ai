"""Parquet unit decoding and analysis unit pins on recorded dataset versions."""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp import server
from data_mcp.frames.parse import frame_from_parquet_bytes
from dfo_frame_grammar.grammar import UnitRequest
from fastmcp import Client
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording

from .support.version_frames import AID_FRAME, recorded_version_frames

EUR_CURRENT = {"currency": "EUR", "prices": "current"}
USD_CONSTANT_2024 = {
    "currency": "USD",
    "prices": "constant",
    "base_year": 2024,
    "deflation_basis": "donor",
}

# The text apis writes for each converted unit: JCS, keys in code-point order.
_UNIT_TEXT = {
    "EUR_CURRENT": '{"currency":"EUR","prices":"current"}',
    "USD_CONSTANT_2024": (
        '{"base_year":2024,"currency":"USD","deflation_basis":"donor","prices":"constant"}'
    ),
}

_STAT_VAR = "dcid:GrossDisbursements_Converted"
_KENYA = "country/KEN"
_SENEGAL = "country/SEN"
_VALUES = {
    (_KENYA, "2022"): 255864.18,
    (_KENYA, "2023"): 783333.35,
    (_KENYA, "2024"): 460681.0254,
    (_SENEGAL, "2022"): 98100.5,
    (_SENEGAL, "2023"): 120400.25,
    (_SENEGAL, "2024"): 153000.0342,
}


def _artifact(unit_text: str) -> bytes:
    """A `get_data(place_types=true)` Parquet artifact in the apis service's layout: canonical
    column order, every grain column a string, `unit` the text `unit_text` on every
    row, an all-null `status` column, and each party's kind, which a sum across the
    recipients reads."""
    keys = sorted(_VALUES)
    rows = len(keys)
    table = pa.table(
        {
            "stat_var": pa.array([_STAT_VAR] * rows),
            "financingProvider": pa.array(["country/FRA"] * rows),
            "financingRecipient": pa.array([recipient for recipient, _ in keys]),
            "time_period": pa.array([year for _, year in keys]),
            "value": pa.array([_VALUES[key] for key in keys], type=pa.float64()),
            "unit": pa.array([unit_text] * rows, type=pa.string()),
            "measurementMethod": pa.nulls(rows, type=pa.string()),
            "provenance": pa.array(["dcid:dc/base/OECD_CRS"] * rows),
            "status": pa.nulls(rows, type=pa.string()),
            "financingProvider_party_kind": pa.array(["party"] * rows),
            "financingRecipient_party_kind": pa.array(["party"] * rows),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def test_a_converted_unit_text_cell_decodes_to_its_request() -> None:
    frame = frame_from_parquet_bytes(_artifact(_UNIT_TEXT["USD_CONSTANT_2024"]))

    units = {row[frame.columns.index("unit")] for row in frame.rows}
    assert units == {
        UnitRequest(currency="USD", prices="constant", base_year=2024, deflation_basis="donor")
    }


def test_a_ref_unit_text_cell_decodes_to_the_ref() -> None:
    frame = frame_from_parquet_bytes(_artifact("CurrencyUSD"))

    units = {row[frame.columns.index("unit")] for row in frame.rows}
    assert units == {"CurrencyUSD"}


async def test_a_pin_must_match_the_unit_of_the_recorded_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The version already binds its unit, so a matching pin needs no filter."""
    for flag in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
        monkeypatch.setenv(flag, "true")
    principal = "test-refresh"
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", principal)
    arguments = {
        "frame_ref": AID_FRAME,
        "aggregation": "sum",
        "group_by": ["financingRecipient", "time_period"],
    }

    with only_v2_apis_requests() as paths:
        async with (
            recorded_version_frames(
                v2_graph_enabled=True, live_refresh_principal=principal
            ) as apis,
            Client(server.mcp) as client,
        ):
            accepted = await client.call_tool("aggregate", {**arguments, "unit": "CurrencyUSD"})
            recorded = recording("call_aggregate")
            assert accepted.structured_content is not None
            assert accepted.structured_content["spec_id"] == recorded.dataset_id
            assert accepted.structured_content["content_version"] == recorded.version_id
            assert accepted.structured_content["rows"] == 10
            builds = apis.routes().count("POST /v2/datasets")
            assert builds == 1

            refused = await client.call_tool(
                "aggregate", {**arguments, "unit": EUR_CURRENT}, raise_on_error=False
            )
            assert refused.is_error
            assert refused.structured_content is not None
            assert refused.structured_content["code"] == "op_spec_invalid"
            assert refused.structured_content["fix"]["reason"] == "unit_pin"
            assert apis.routes().count("POST /v2/datasets") == builds

    assert f"/v2/datasets/{AID_FRAME['spec_id']}/versions/{AID_FRAME['content_version']}" in paths
