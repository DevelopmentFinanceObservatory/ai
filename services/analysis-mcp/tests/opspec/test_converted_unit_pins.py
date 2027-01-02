"""A converted or composed unit as a verb's unit pin, called through the MCP
server.

Each frame here mixes two converted units or two composed units, so every
verb refuses it unpinned as `unit_heterogeneous`. The refusal's
`fix["units"]` lists each unit in the form the pin parameter accepts, and
passing one back verbatim resolves the call in one further call (issue #276).
"""

from __future__ import annotations

from typing import Any

import pytest
from analysis_mcp import server
from analysis_mcp.frames.trace import AppliedPolicy, ExecutionRecord, Trace
from analysis_mcp.opspec.identity import op_spec_hash_for
from analysis_mcp.opspec.models import AggregateOpSpec
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from dfo_frame_grammar import Frame
from fastmcp import Client

from ..support.engine_identity import EXECUTION_IDENTITY
from ..support.runner_replay import frame_digest

# A constant-price cell names whose prices deflated it, as every conversion
# writes it, and dfo-apis refuses a constant-price pin that names no basis.
EUR_CONSTANT = {
    "currency": "EUR",
    "prices": "constant",
    "base_year": 2020,
    "deflation_basis": "donor",
}
USD_CURRENT = {"currency": "USD", "prices": "current"}
EUR_PER_KM = {"numerator": EUR_CONSTANT, "denominator": "dcid:SquareKilometer"}
USD_PER_PERSON = {"numerator": "dcid:USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}
STAT_VAR = "dcid:ConvertedStatVar"
OTHER_STAT_VAR = "dcid:OtherConvertedStatVar"


def _minimal_trace() -> Trace:
    op_spec = AggregateOpSpec(
        frame_ref=FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32),
        aggregation="sum",
    )
    return Trace(
        upstream_trace={
            "graph_revision": "rev_test",
            "source_revisions": [{"source": "test", "revision": "1"}],
            "facets": [],
            "conversion": None,
        },
        frame_content_version="cv_" + "d" * 32,
        op_spec_hash=op_spec_hash_for(op_spec),
        execution_record=ExecutionRecord(content="{}"),
        applied_policy=AppliedPolicy(),
        content_version="ocv_" + "c" * 32,
        input_content_versions=["cv_" + "b" * 32],
        execution_identity=EXECUTION_IDENTITY,
    )


@pytest.fixture(
    params=[(EUR_CONSTANT, USD_CURRENT), (EUR_PER_KM, USD_PER_PERSON)],
    ids=["converted", "composed"],
)
def units(request: pytest.FixtureRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """The two units a mixed frame holds, in the order a refusal lists them."""
    return request.param


async def _seed_mixed(
    store: InMemoryMaterialisationStore,
    units: tuple[dict[str, Any], dict[str, Any]],
    *,
    stat_var: str = STAT_VAR,
) -> dict[str, str]:
    """A two-donor, two-year frame holding every row once in each of
    `units`, the shape `get_data` returns when a definition's members
    convert into different units."""
    frame = Frame.build(
        role_keys=["donor"],
        rows=[
            {
                "stat_var": stat_var,
                "donor": donor,
                "time_period": year,
                "value": value * scale,
                "unit": unit,
            }
            for unit, scale in zip(units, (1.0, 2.0), strict=True)
            for donor, base in (("dcid:DonorA", 10.0), ("dcid:DonorB", 20.0))
            for year, value in (("2020", base), ("2021", base * 1.5))
        ],
    )
    token = frame_digest(frame)
    ref = FrameRef(spec_id=f"spec_{token}", content_version=f"cv_{token}")
    await store.put(ref, frame=frame, trace=_minimal_trace(), writer="test")
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


@pytest.fixture
async def store(monkeypatch: pytest.MonkeyPatch) -> InMemoryMaterialisationStore:
    store = InMemoryMaterialisationStore()

    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return store

    monkeypatch.setattr(server, "_build_store", _stub_build_store)
    return store


# The key `_call` keeps a call's digest under, beside its structured content.


def _pair(result: dict[str, Any]) -> dict[str, str]:
    return {"spec_id": result["spec_id"], "content_version": result["content_version"]}


_DONOR_A = {"donor": "dcid:DonorA"}
_DONOR_B = {"donor": "dcid:DonorB"}
# The entity bindings of each verb that reads two slices of one frame.
_ENTITY_ARGUMENTS = {
    "compare": {"left_entity": _DONOR_A, "right_entity": _DONOR_B},
    "sum_of": {"left_entity": _DONOR_A, "right_entity": _DONOR_B},
    "share_of": {"numerator_entity": _DONOR_A},
    "quotient_of": {"numerator_entity": _DONOR_A, "denominator_entity": _DONOR_B},
}


async def _arguments(
    verb: str,
    store: InMemoryMaterialisationStore,
    units: tuple[dict[str, Any], dict[str, Any]] = (EUR_CONSTANT, USD_CURRENT),
) -> dict[str, Any]:
    """Arguments for `verb` over frames mixing `units`, without any unit pin."""
    frame_ref = await _seed_mixed(store, units)
    if verb == "aggregate":
        return {"frame_ref": frame_ref, "aggregation": "sum", "group_by": ["donor"]}
    if verb == "rank":
        return {"frame_ref": frame_ref, "rank_by": ["donor"], "aggregation": "sum"}
    if verb == "growth":
        return {
            "frame_ref": frame_ref,
            "window_start": "2020",
            "window_end": "2021",
            "entity_by": ["donor"],
        }
    if verb in _ENTITY_ARGUMENTS:
        return {"frame_ref": frame_ref, **_ENTITY_ARGUMENTS[verb]}
    return {
        "frame_ref": frame_ref,
        "right_frame_ref": await _seed_mixed(store, units, stat_var=OTHER_STAT_VAR),
    }


# Each verb's unit-pin parameters, as its `unit_heterogeneous` refusal names them.
# The field of each verb's summary facts that names the unit a pin resolved.

PIN_PARAMETERS = {
    "aggregate": ("unit",),
    "rank": ("unit",),
    "growth": ("unit",),
    "compare": ("left_unit", "right_unit"),
    "sum_of": ("left_unit", "right_unit"),
    "share_of": ("numerator_unit", "denominator_unit"),
    "quotient_of": ("numerator_unit", "denominator_unit"),
    "join": ("left_unit", "right_unit"),
}


async def test_every_unit_pin_advertises_a_composed_unit_as_a_refusal_s_object() -> None:
    """Each pin's input schema states the converted object's members beside
    the ref string. A composed unit is copied from a refusal, so the schema
    admits an object for it and spells out none of its members. The sentence
    saying so is declared once per tool (`common.mcp.declaration`)."""
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    for verb, parameters in PIN_PARAMETERS.items():
        composed_forms = []
        for parameter in parameters:
            forms = tools[verb].input_schema["properties"][parameter]["anyOf"]
            converted, composed = [form for form in forms if form["type"] == "object"]
            assert converted["required"] == ["currency", "prices"]
            assert converted["additionalProperties"] is False
            assert composed.keys() <= {"type", "description"}
            composed_forms.append(composed)
        assert any(
            "unit_heterogeneous" in composed.get("description", "") for composed in composed_forms
        ), verb


async def test_a_malformed_composed_pin_is_refused_before_any_engine_runs(
    store: InMemoryMaterialisationStore,
) -> None:
    arguments = await _arguments("aggregate", store, (EUR_PER_KM, USD_PER_PERSON))

    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "aggregate",
            {**arguments, "unit": {"numerator": "dcid:USDollar", "denominator": EUR_PER_KM}},
            raise_on_error=False,
        )

    assert result.is_error is True


async def test_a_malformed_converted_pin_is_refused_before_any_engine_runs(
    store: InMemoryMaterialisationStore,
) -> None:
    arguments = await _arguments("aggregate", store)

    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "aggregate",
            {**arguments, "unit": {"currency": "EUR", "prices": "constant"}},
            raise_on_error=False,
        )

    assert result.is_error is True
