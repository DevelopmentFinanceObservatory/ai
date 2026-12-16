"""One part, one key: every reading of a part is decided under the measure of its v2 definition.

`harness.cards.units.price_decisions.part_key` keys a decision on prices by what a part's
identity version 2 definition measures. A version 1 block keys only through the definition
dfo-apis' route 5 imports its identity to (`part_key_of_record`), here dfo-apis' recorded
answer (`testkit.harness.data_mcp_definitions.recorded_import_definition`). Over every spec
block the recorded fixtures hold that dfo-apis imports, the block, the source read from it,
the imported definition over other years and in constant prices of its own currency, and
each reading Search offers of it in another unit, read through its own import, all key the
same. A block dfo-apis refuses to import, or one read with no import, keys as its spec_id.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from harness.cards.units.offer import ref_unit
from harness.cards.units.price_decisions import part_key, part_key_of_record
from harness.db.price_key_rewrite import Recorded
from harness.pipeline.prices import source_unit
from harness.plan.search.answer import spec_block_view
from harness.plan.search.envelope import source_from_spec_block
from testkit.harness.data_mcp_definitions import recorded_import_definition

from ...support.tools.orchestrator_tools import us_total_part

_ROOT = Path(__file__).parents[5]
# Where the recorded spec blocks are: the planner-entry recordings and the
# harness fixtures.
_RECORDED = ("evals/src/**/*.json", "services/harness/tests/fixtures/**/*.json")
_WINDOW = {"kind": "range", "from": 2001, "to": 2003}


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


def _priced_siblings(block: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The definitions of the readings the recorded version 1 `block` offers of its part
    in another unit, by spec_id: each of its `resolved.alternative_measures` whose
    identity's unit facet names a unit (`ref_unit`)."""
    siblings: dict[str, Mapping[str, Any]] = {}
    for alternative in (block.get("resolved") or {}).get("alternative_measures") or ():
        definition = alternative.get("definition") or {}
        facet = ((definition.get("identity") or {}).get("facets") or {}).get("unit")
        ref = facet.get("ref") if isinstance(facet, Mapping) else facet
        if definition.get("spec_id") and ref_unit(ref) is not None:
            siblings[str(definition["spec_id"])] = definition
    return siblings


def _imported(block: Mapping[str, Any]) -> dict[str, Any] | None:
    """The definition dfo-apis imports `block`'s version 1 identity to."""
    return recorded_import_definition(block["definition"]["identity"])


def _as(block: Mapping[str, Any], identity: Mapping[str, Any]) -> dict[str, Any]:
    """`block` stating `identity`, as Search answers a resolve of it."""
    restated = copy.deepcopy(dict(block))
    restated["definition"]["identity"] = dict(identity)
    return restated


def _readings(block: Mapping[str, Any], imported: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Each reading of the part `block` states, named, with its key: `imported` is the
    definition dfo-apis imports the block to."""
    spec_id = block["spec_id"]
    source = source_from_spec_block(block)
    yield "source", part_key(spec_id, source=source, definition_of={spec_id: imported}.get)
    window = {**imported, "window": _WINDOW}
    yield "window", part_key(spec_id, block=block, definition_of={spec_id: window}.get)
    currency = source_unit(source).currency
    if currency is not None:
        unit = {"currency": currency, "prices": "constant", "base_year": 2022}
        series = {**imported, "unit": unit}
        yield "unit-request", part_key(spec_id, block=block, definition_of={spec_id: series}.get)
    for sibling, definition in _priced_siblings(block).items():
        offered = recorded_import_definition(definition["identity"])
        assert offered is not None, f"dfo-apis imports no reading {sibling} of {spec_id}"
        yield (
            f"sibling {sibling}",
            part_key(
                sibling,
                block=_as(block, definition["identity"]),
                definition_of={sibling: offered}.get,
            ),
        )


_BLOCKS = _recorded_blocks()
_IMPORTED = {
    spec_id: imported for spec_id, block in _BLOCKS.items() if (imported := _imported(block))
}


def test_the_recordings_hold_the_blocks_read() -> None:
    assert len(_BLOCKS) > 200
    assert len(_IMPORTED) > 250


@pytest.mark.parametrize("spec_id", list(_IMPORTED))
def test_every_reading_of_a_part_keys_as_the_part(spec_id: str) -> None:
    block, imported = _BLOCKS[spec_id], _IMPORTED[spec_id]
    key = part_key_of_record(spec_id, Recorded(spec_id, blocks=(block,), definitions=(imported,)))
    assert key is not None and key.startswith("part_")

    assert {name: reading for name, reading in _readings(block, imported) if reading != key} == {}
    # Unimported, the version 1 block states no measure.
    assert part_key(spec_id, block=block) == spec_id


def test_a_block_dfo_apis_refuses_to_import_keys_as_its_spec_id() -> None:
    refused = [spec_id for spec_id in _BLOCKS if spec_id not in _IMPORTED]
    assert refused

    assert {
        spec_id: key
        for spec_id in refused
        if (key := part_key_of_record(spec_id, Recorded(spec_id, blocks=(_BLOCKS[spec_id],))))
        is not None
    } == {}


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


def _v1_dac2a_block() -> dict[str, Any]:
    path = _ROOT / "services/harness/tests/fixtures/agents/dac2a_inclusive_spec_block.json"
    return json.loads(path.read_text())


def test_a_v1_identity_and_a_v2_copy_of_its_import_key_as_one_part() -> None:
    """A version 1 dataset read through its import, and a `/v2` window copy of the
    imported dataset read with the definition dfo-apis states for the copy, key as one
    part; a copy measuring another netting basis keys as another."""
    block = _v1_dac2a_block()
    imported = _imported(block)
    assert imported is not None
    copied, other = "spec_" + "3" * 32, "spec_" + "4" * 32
    window_copy = {**imported, "window": {"kind": "range", "from": 2010, "to": 2023}}
    gross = copy.deepcopy(window_copy)
    gross["shape"]["slots"]["nettingBasis"] = "Gross"
    spec_id = block["spec_id"]

    key = part_key_of_record(spec_id, Recorded(spec_id, blocks=(block,), definitions=(imported,)))

    assert key is not None and key.startswith("part_")
    assert part_key(copied, block=_v2_view(copied), definition_of={copied: window_copy}.get) == key
    assert part_key(other, block=_v2_view(other), definition_of={other: gross}.get) != key
