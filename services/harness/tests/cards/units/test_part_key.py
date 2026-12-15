"""One part, one key: every reading of a part is decided under the same key.

`harness.cards.units.price_decisions.part_key` keys a decision on prices by what a part
measures. Over every spec block the recorded fixtures hold, the block, the
source read from it, a copy of it over other years, the series requesting it
in constant prices of its own currency, and each reading Search offers of it
in another unit all key the same.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from data_mcp.definitions.writes import unit_identity, windowed_identity
from harness.cards.units.offer import alternatives, definition_unit
from harness.cards.units.price_decisions import part_key
from harness.pipeline.prices import source_unit
from harness.plan.search.answer import spec_block_view
from harness.plan.search.envelope import source_from_spec_block
from harness.wire.units import UnitChoice

from ...support.tools.orchestrator_tools import _sibling_part, us_total_part

_ROOT = Path(__file__).parents[5]
# Where the recorded spec blocks are: the planner-entry recordings and the
# harness fixtures.
_RECORDED = ("evals/src/**/*.json", "services/harness/tests/fixtures/**/*.json")
_WINDOW = {"kind": "range", "start_year": 2001, "end_year": 2003}


def _blocks(value: Any) -> Iterator[Mapping[str, Any]]:
    """Every spec block in `value`, a parsed JSON document."""
    if isinstance(value, Mapping):
        definition = value.get("definition")
        if (
            isinstance(definition, Mapping)
            and isinstance(definition.get("identity"), Mapping)
            and isinstance(value.get("resolved"), Mapping)
            and isinstance(value.get("spec_id"), str)
        ):
            yield value
        for nested in value.values():
            yield from _blocks(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _blocks(nested)


def _recorded_blocks() -> dict[str, Mapping[str, Any]]:
    blocks: dict[str, Mapping[str, Any]] = {}
    for pattern in _RECORDED:
        for path in sorted(_ROOT.glob(pattern)):
            try:
                document = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            for block in _blocks(document):
                blocks.setdefault(block["spec_id"], block)
    return blocks


def _as(block: Mapping[str, Any], identity: Mapping[str, Any]) -> dict[str, Any]:
    """`block` stating `identity`, as Search answers a resolve of it."""
    restated = copy.deepcopy(dict(block))
    restated["definition"]["identity"] = dict(identity)
    return restated


def _readings(block: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Each reading of the part `block` states, named, with its key."""
    spec_id = block["spec_id"]
    identity = block["definition"]["identity"]
    source = source_from_spec_block(block)
    yield "source", part_key(spec_id, source=source)
    yield "window", part_key(spec_id, block=_as(block, windowed_identity(identity, _WINDOW)[1]))
    currency = source_unit(source).currency
    if currency is not None:
        unit = UnitChoice.model_validate(
            {"currency": currency, "prices": "constant", "base_year": 2022}
        )
        series = unit_identity(identity, unit.model_dump(mode="json", exclude_none=True))[1]
        yield "unit-request", part_key(spec_id, block=_as(block, series))
    for sibling, definition in alternatives(block).items():
        if definition_unit(definition) is None:
            # Another measure Search offers beside the part, not a reading of it.
            continue
        offered = definition["identity"]
        yield f"sibling {sibling}", part_key(spec_id, block=_as(block, offered))


_BLOCKS = _recorded_blocks()


def test_the_recordings_hold_the_blocks_read() -> None:
    assert len(_BLOCKS) > 200


@pytest.mark.parametrize(
    "block", [*_BLOCKS.values(), _sibling_part()], ids=[*_BLOCKS, "constant-sibling"]
)
def test_every_reading_of_a_part_keys_as_the_part(block: Mapping[str, Any]) -> None:
    key = part_key(block["spec_id"], block=block)
    assert key.startswith("part_")

    assert {name: reading for name, reading in _readings(block) if reading != key} == {}


# A `/v2` definition of US total ODA in current US dollars, as route 6 serves it.
_V2_DEFINITION: dict[str, Any] = {
    "identity_version": 2,
    "shape": {"measure": "dcid:Amount", "population_type": "dcid:ODA"},
    "roles": {"provider": ["country/USA"]},
    "window": {"kind": "all"},
    "unit": {"currency": "USD", "prices": "current"},
}


def _v2_view(dataset: str) -> dict[str, Any]:
    """A route 4 part describing `dataset`, as the readers that read blocks hold it."""
    part = us_total_part(dataset)
    return spec_block_view(part, part=part)


def test_window_copies_of_a_v2_measure_key_as_one_part() -> None:
    """Two `/v2` datasets of one measure over other windows, each read with the
    definition dfo-apis stores for it, key as one part; with no definition the
    view keys by its own id, which every window copy changes."""
    first, second = "spec_" + "1" * 32, "spec_" + "2" * 32
    copy_ = {**_V2_DEFINITION, "window": {"kind": "range", "start_year": 2010, "end_year": 2022}}

    keyed = part_key(first, block=_v2_view(first), definition_of={first: _V2_DEFINITION}.get)

    assert keyed.startswith("part_")
    assert part_key(second, block=_v2_view(second), definition_of={second: copy_}.get) == keyed
    assert part_key(first, block=_v2_view(first)) == first


# The route 6 definition of the dataset `dac2a_inclusive_spec_block.json` holds, as
# dfo-apis imports its version 1 identity under the cutover taxonomy
# (`dfo_apis.v2.edits.public_base`), over the window of a route 5 copy of it.
_IMPORTED_DAC2A: dict[str, Any] = {
    "facets": {"provenance": "provenance/ONEDAC2aBilateralAndImputedMultilateral"},
    "family": "provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    "identity_version": 2,
    "roles": {"provider": ["country/USA"], "recipient": ["country/KEN"]},
    "shape": {
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac2aAidType": "DAC2aAidType206",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Net",
        },
        "stat_type": "measuredValue",
    },
    "window": {"from": 2010, "kind": "range", "to": 2023},
}


def _v1_dac2a_block() -> dict[str, Any]:
    path = _ROOT / "services/harness/tests/fixtures/agents/dac2a_inclusive_spec_block.json"
    return json.loads(path.read_text())


def test_a_v1_identity_and_its_v2_definition_key_as_one_part() -> None:
    """A version 1 dataset and a `/v2` copy of it, read with the definition dfo-apis
    states for the copy, key as one part; a copy measuring another netting basis
    keys as another."""
    block = _v1_dac2a_block()
    copied, other = "spec_" + "3" * 32, "spec_" + "4" * 32
    gross = copy.deepcopy(_IMPORTED_DAC2A)
    gross["shape"]["slots"]["nettingBasis"] = "Gross"

    key = part_key(block["spec_id"], block=block)

    assert key.startswith("part_")
    assert (
        part_key(copied, block=_v2_view(copied), definition_of={copied: _IMPORTED_DAC2A}.get) == key
    )
    assert part_key(other, block=_v2_view(other), definition_of={other: gross}.get) != key
