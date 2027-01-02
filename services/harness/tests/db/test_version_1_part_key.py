"""A version 1 part keys through its import, as the conversion of stored records reads it.

`harness.cards.units.price_decisions.part_key` keys a decision on prices by what a part's
identity version 2 definition measures. A version 1 block keys only through the definition
dfo-apis' route 5 imports its identity to, here dfo-apis' recorded answer
(`testkit.harness.data_mcp_definitions.recorded_import_definition`), with its source read
as the conversion reads a version 1 block (`harness.db.version_1.source`): the key
`harness.db.price_key_rewrite.imported_part_key` gives, which stored decisions on it hold.
Over every spec block the recorded fixtures hold that dfo-apis imports, that key, the
imported definition read with the block's source over other years and in constant prices
of its own currency, and each reading Search offers of it in another unit, read through
its own import, all key the same. A block dfo-apis refuses to import, or one read with no
import, keys as its spec_id.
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
from harness.db import version_1
from harness.db.conversion import Recorded
from harness.db.price_key_rewrite import imported_part_key
from harness.pipeline.prices import source_unit
from harness.plan.search.answer import spec_block_view
from testkit.harness.data_mcp_definitions import described_part, recorded_import_definition

_ROOT = Path(__file__).parents[4]
# Where the recorded spec blocks are: the v1 envelopes data-mcp's `/v2` answers were
# projected from, the evals fixtures, and the harness fixtures.
_RECORDED = (
    "services/data-mcp/tests/fixtures-v2/v1/*.json",
    "evals/src/**/*.json",
    "services/harness/tests/fixtures/**/*.json",
)
_WINDOW = {"kind": "range", "from": 2001, "to": 2003}


def _blocks(value: Any) -> Iterator[Mapping[str, Any]]:
    """Every version 1 spec block in `value`, a parsed JSON document."""
    if isinstance(value, Mapping):
        if version_1.is_block(value) and isinstance(value.get("spec_id"), str):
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
    source = version_1.source(block)
    yield "source", part_key(spec_id, source=source, definition_of={spec_id: imported}.get)
    window = {**imported, "window": _WINDOW}
    yield "window", part_key(spec_id, source=source, definition_of={spec_id: window}.get)
    currency = source_unit(source).currency
    if currency is not None:
        unit = {"currency": currency, "prices": "constant", "base_year": 2022}
        series = {**imported, "unit": unit}
        yield (
            "unit-request",
            part_key(spec_id, source=source, definition_of={spec_id: series}.get),
        )
    for sibling, definition in _priced_siblings(block).items():
        offered = recorded_import_definition(definition["identity"])
        assert offered is not None, f"dfo-apis imports no reading {sibling} of {spec_id}"
        yield (
            f"sibling {sibling}",
            part_key(
                sibling,
                source=version_1.source(_as(block, definition["identity"])),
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
    key = imported_part_key(block=block, definition=imported)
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


def _v2_view(dataset: str) -> dict[str, Any]:
    """A route 4 part describing `dataset`, US total ODA served in current US dollars, as
    the readers that read blocks hold it."""
    part = described_part(dataset, "US total ODA")
    part["names"] = [
        {
            "about": "unit:",
            "kind": "unit",
            "label": "CurrencyUSD",
            "node": "CurrencyUSD",
            "origin": "asked",
        }
    ]
    return spec_block_view(part)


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

    key = imported_part_key(block=block, definition=imported)

    assert key is not None and key.startswith("part_")
    assert part_key(copied, block=_v2_view(copied), definition_of={copied: window_copy}.get) == key
    assert part_key(other, block=_v2_view(other), definition_of={other: gross}.get) != key
