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
from data_mcp.definitions.writes import windowed_identity
from harness.cards.units.offer import alternatives, definition_unit
from harness.cards.units.price_decisions import part_key
from harness.cards.units.series import series_identity, sibling_identity
from harness.pipeline.prices import source_unit
from harness.plan.search.envelope import source_from_spec_block
from harness.wire.units import UnitChoice

from ...support.tools.orchestrator_tools import _sibling_part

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
        series = series_identity(identity, facets=None, unit=unit)[1]
        yield "unit-request", part_key(spec_id, block=_as(block, series))
    for sibling, definition in alternatives(block).items():
        if definition_unit(definition) is None:
            # Another measure Search offers beside the part, not a reading of it.
            continue
        offered = sibling_identity(block, sibling)
        assert offered is not None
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
