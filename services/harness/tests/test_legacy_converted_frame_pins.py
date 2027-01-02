"""Converted frame pins through the rollback tree runner's recorded answers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pyarrow as pa
import pytest
from analysis_mcp import server
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from data_mcp.frames.parse import frame_from_parquet_bytes
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT
from dfo_frame_grammar import canonical_frame_bytes
from fastmcp import Client

from .support.runner_frames import result_table
from .test_converted_frame_pins import (
    _KENYA,
    _SENEGAL,
    _UNIT_TEXT,
    _VALUES,
    EUR_CURRENT,
    USD_CONSTANT_2024,
    _artifact,
)


@pytest.fixture(autouse=True)
def _rollback_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
        monkeypatch.setenv(flag, "false")


_KENYA_TOTAL = 255864.18 + 783333.35 + 460681.0254


_SENEGAL_TOTAL = 98100.5 + 120400.25 + 153000.0342


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    store = InMemoryMaterialisationStore()
    set_store(store)
    yield store
    set_store(None)


async def _register(store: InMemoryMaterialisationStore, artifact: bytes) -> dict[str, str]:
    """Decode `artifact` through data-mcp's own reader and hold it the way
    `register_canonical` does, under a frame reference its rows name."""
    frame = frame_from_parquet_bytes(artifact)
    token = hashlib.sha256(canonical_frame_bytes(frame)).hexdigest()[:32]
    ref = FrameRef(spec_id=f"spec_{token}", content_version=f"cv_{token}")
    trace = MaterialisationTrace(
        upstream_trace={"graph_revision": "g1", "facets": []},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
    )
    await store.put(ref, frame=frame, trace=trace, writer="test")
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


async def _call(tool: str, arguments: Mapping[str, object]) -> dict[str, Any]:
    async with Client(server.mcp) as client:
        result = await client.call_tool(tool, dict(arguments), raise_on_error=False)
    assert result.structured_content is not None
    return result.structured_content


async def _held(result: dict[str, Any]) -> pa.Table:
    """The result frame's rows as dfo-apis serves them."""
    assert "code" not in result, result
    return await result_table(result)


def _verb_arguments(verb: str, frame_ref: dict[str, str], pin: object) -> dict[str, object]:
    if verb == "rank":
        return {
            "frame_ref": frame_ref,
            "rank_by": ["financingRecipient"],
            "aggregation": "sum",
            "unit": pin,
        }
    if verb == "aggregate":
        return {
            "frame_ref": frame_ref,
            "aggregation": "sum",
            "group_by": ["financingRecipient"],
            "unit": pin,
        }
    return {
        "frame_ref": frame_ref,
        "numerator_entity": {"financingRecipient": _KENYA},
        "numerator_unit": pin,
        "denominator_unit": pin,
    }


def _result_unit(frame: pa.Table) -> object:
    """The one unit of a result's rows: a unit ref, or a converted unit's request
    as its object."""
    (cell,) = {json.dumps(cell, sort_keys=True) for cell in frame.column("unit").to_pylist()}
    unit = json.loads(cell)
    if unit["ref"] is not None:
        return unit["ref"]
    return {key: value for key, value in unit["request"].items() if value is not None}


@pytest.mark.parametrize("verb", ["rank", "aggregate", "share_of"])
@pytest.mark.parametrize(
    ("unit_key", "pin"),
    [("EUR_CURRENT", EUR_CURRENT), ("USD_CONSTANT_2024", USD_CONSTANT_2024)],
)
async def test_a_converted_pin_resolves_a_converted_frame(
    verb: str, unit_key: str, pin: dict[str, object], store: InMemoryMaterialisationStore
) -> None:
    frame_ref = await _register(store, _artifact(_UNIT_TEXT[unit_key]))

    frame = await _held(await _call(verb, _verb_arguments(verb, frame_ref, pin)))

    # A share states its result in per cent, and divides only amounts in the pin.
    assert _result_unit(frame) == (PERCENT_UNIT if verb == "share_of" else pin)
    values = frame.column("value").to_pylist()
    if verb == "share_of":
        years = frame.column("time_period").to_pylist()
        assert dict(zip(years, values, strict=True)) == {
            year: pytest.approx(
                100 * _VALUES[_KENYA, year] / (_VALUES[_KENYA, year] + _VALUES[_SENEGAL, year])
            )
            for year in ("2022", "2023", "2024")
        }
    else:
        recipients = frame.column("financingRecipient").to_pylist()
        assert dict(zip(recipients, values, strict=True)) == {
            _KENYA: pytest.approx(_KENYA_TOTAL),
            _SENEGAL: pytest.approx(_SENEGAL_TOTAL),
        }


@pytest.mark.parametrize("verb", ["rank", "aggregate", "share_of"])
async def test_a_mismatched_converted_pin_still_refuses_unit_heterogeneous(
    verb: str, store: InMemoryMaterialisationStore
) -> None:
    frame_ref = await _register(store, _artifact(_UNIT_TEXT["EUR_CURRENT"]))

    refusal = await _call(verb, _verb_arguments(verb, frame_ref, USD_CONSTANT_2024))

    assert refusal["code"] == "unit_heterogeneous"
    assert refusal["fix"]["units"] == [EUR_CURRENT]
    assert (
        "unit='converted to constant 2024 prices, US dollars, donor prices' is not one of the "
        "units this frame declares: ['converted to current prices, euros']"
    ) in refusal["message"]


@pytest.mark.parametrize("verb", ["rank", "aggregate", "share_of"])
async def test_a_ref_unit_frame_resolves_its_ref_pin(
    verb: str, store: InMemoryMaterialisationStore
) -> None:
    frame_ref = await _register(store, _artifact("CurrencyUSD"))

    frame = await _held(await _call(verb, _verb_arguments(verb, frame_ref, "CurrencyUSD")))

    assert _result_unit(frame) == (PERCENT_UNIT if verb == "share_of" else "CurrencyUSD")


async def test_a_converted_pin_on_a_ref_unit_frame_refuses_unit_heterogeneous(
    store: InMemoryMaterialisationStore,
) -> None:
    frame_ref = await _register(store, _artifact("CurrencyUSD"))

    refusal = await _call("rank", _verb_arguments("rank", frame_ref, EUR_CURRENT))

    assert refusal["code"] == "unit_heterogeneous"
    assert refusal["fix"]["units"] == ["CurrencyUSD"]
