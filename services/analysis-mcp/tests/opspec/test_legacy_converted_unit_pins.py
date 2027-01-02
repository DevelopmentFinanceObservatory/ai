"""Rollback coverage for the analysis runner."""

from __future__ import annotations

from typing import Any

import pytest
from analysis_mcp import server
from analysis_mcp.summary.checks import VerbSummary
from common.apis.legacy.derived_replay import ANALYSIS_PATH
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.reading.figures import unit_reading
from dfo_frame_grammar.grammar import unit_cell_from_json
from fastmcp import Client

from ..support.runner_replay import ReplayedRunner, request_key
from .test_converted_unit_pins import (
    _DONOR_A,
    EUR_CONSTANT,
    EUR_PER_KM,
    PIN_PARAMETERS,
    USD_CURRENT,
    USD_PER_PERSON,
    _arguments,
)
from .test_converted_unit_pins import (
    store as store,  # noqa: PLC0414 -- register the shared pytest fixture
)
from .test_converted_unit_pins import (
    units as units,  # noqa: PLC0414 -- register the shared pytest fixture
)

_DIGEST = "_digest"


async def _call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with Client(server.mcp) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    assert result.structured_content is not None
    return {**result.structured_content, _DIGEST: result.content[0].text}


def digest_of(result: dict[str, Any]) -> str:
    return result[_DIGEST]


_RESOLVED_UNIT = {
    "aggregate": "resolved_unit",
    "rank": "resolved_unit",
    "growth": "resolved_unit",
    "compare": "left_resolved_unit",
    "sum_of": "unit",
    "share_of": "numerator_resolved_unit",
    "quotient_of": "unit",
    "join": "left_resolved_unit",
}


@pytest.mark.parametrize("verb", PIN_PARAMETERS)
async def test_a_mixed_frame_resolves_by_pinning_a_refusal_candidate(
    verb: str,
    store: InMemoryMaterialisationStore,
    units: tuple[dict[str, Any], dict[str, Any]],
    runner: ReplayedRunner,
) -> None:
    arguments = await _arguments(verb, store, units)

    refusal = await _call(verb, arguments)

    assert refusal["code"] == "unit_heterogeneous"
    assert refusal["fix"]["units"] == list(units)

    await _assert_pin_resolves(
        verb, arguments, refusal["fix"]["units"][1], runner=runner, expected=units[1]
    )


@pytest.mark.parametrize("verb", PIN_PARAMETERS)
async def test_a_refusal_candidate_id_passed_back_as_the_pin_resolves_the_frame(
    verb: str,
    store: InMemoryMaterialisationStore,
    units: tuple[dict[str, Any], dict[str, Any]],
    runner: ReplayedRunner,
) -> None:
    arguments = await _arguments(verb, store, units)

    refusal = await _call(verb, arguments)

    assert refusal["code"] == "unit_heterogeneous"
    candidate = refusal["fix"]["disambiguation"]["candidates"][0]
    assert candidate["id"] == units[0]
    await _assert_pin_resolves(verb, arguments, candidate["id"], runner=runner, expected=units[0])


async def _assert_pin_resolves(
    verb: str,
    arguments: dict[str, Any],
    pin: object,
    *,
    runner: ReplayedRunner,
    expected: dict[str, object],
) -> None:
    """Retry `verb` with every unit-pin parameter set to `pin`, and check the
    call succeeds and the runner's summary resolved to `expected`. `quotient_of`
    writes the two pinned sides as one composed unit, and refuses a pin that
    is composed already, and `share_of` resolves to per cent with the pin
    recorded as its numerator's unit. A verb that sums refuses a composed
    pin too:
    `sum_of` on its left side, `aggregate` and `rank` until they take a
    mean, and `share_of` on its two-donor denominator until that side reads
    one donor."""
    arguments = {**arguments, **dict.fromkeys(PIN_PARAMETERS[verb], pin)}
    result = await _call(verb, arguments)

    if "numerator" in expected and verb in ("aggregate", "rank", "sum_of"):
        assert result["code"] == "composed_unit_sum_unsupported"
        assert result["retry_mode"] == "correct_and_retry"
        side = {"side": "left"} if verb == "sum_of" else {}
        assert result["fix"] == {"verb": verb, "unit": expected, **side}
        if verb == "sum_of":
            return
        result = await _call(verb, {**arguments, "aggregation": "mean"})

    if "numerator" in expected and verb == "share_of":
        assert result["code"] == "composed_unit_sum_unsupported"
        assert result["fix"] == {"verb": verb, "unit": expected, "side": "denominator"}
        result = await _call(verb, {**arguments, "denominator_entity": _DONOR_A})

    if verb == "quotient_of":
        if "numerator" in expected:
            assert result["code"] == "quotient_of_side_unit_unsupported"
            assert result["fix"]["reason"] == "composed"
            return
        expected = {"numerator": expected, "denominator": expected}
    assert "code" not in result, result
    # The reply names the frame the runner stored for this call, and the unit
    # its summary resolved, a share's as its numerator's, is the pinned one.
    assert (result["spec_id"], result["content_version"]) in runner.stored.values()
    reply = runner.replies[request_key(ANALYSIS_PATH, runner.requests[-1])]
    summary = VerbSummary.parse(reply["body"]["summary"])
    resolved = getattr(summary.result, _RESOLVED_UNIT[verb])
    assert resolved == unit_cell_from_json(expected)
    assert unit_reading(resolved).label in digest_of(result)


async def test_a_converted_pin_absent_from_the_frame_refuses_with_pinnable_candidates(
    store: InMemoryMaterialisationStore,
) -> None:
    absent = {"currency": "GBP", "prices": "current"}

    refusal = await _call("aggregate", {**await _arguments("aggregate", store), "unit": absent})

    assert refusal["code"] == "unit_heterogeneous"
    assert refusal["fix"]["pinned_unit"] == absent
    assert refusal["fix"]["units"] == [EUR_CONSTANT, USD_CURRENT]
    assert refusal["message"] == (
        "unit='converted to current prices, pounds sterling' is not one of the units this "
        "frame declares: ['converted to constant 2020 prices, euros, donor prices', "
        "'converted to current prices, US dollars']. Retry with `unit` set to one of these "
        'values: {"currency": "EUR", "prices": "constant", "base_year": 2020, '
        '"deflation_basis": "donor"}, '
        '{"currency": "USD", "prices": "current"}.'
    )


async def test_a_composed_pin_absent_from_the_frame_refuses_with_pinnable_candidates(
    store: InMemoryMaterialisationStore,
) -> None:
    arguments = await _arguments("aggregate", store, (EUR_PER_KM, USD_PER_PERSON))
    absent = {"numerator": "dcid:USDollar", "denominator": "dcid:SquareKilometer"}

    refusal = await _call("aggregate", {**arguments, "unit": absent})

    assert refusal["code"] == "unit_heterogeneous"
    assert refusal["fix"]["pinned_unit"] == absent
    assert refusal["fix"]["units"] == [EUR_PER_KM, USD_PER_PERSON]
