"""`harness.agents.planner.submit.pins.canonical_pins`: a pin the planner writes
naming an id from before the conversation's conversion to `/v2` datasets.

An aliased pin moves to the `/v2` dataset it became; a pin of a dataset dfo-apis
refused to import is refused `source_not_offered`, as no later search mends it.
"""

from __future__ import annotations

from typing import Final

import pytest
from harness.agents.planner.submit.pins import canonical_pins
from harness.pipeline.results import ProblemCode
from harness.plan.model.requirements import DatasetRequirement, Entity
from harness.plan.terms.records import Period

_V1: Final = "spec_" + "1" * 32
_V2: Final = "spec_" + "2" * 32
_GONE: Final = "spec_" + "9" * 32
_IDS: Final = {"aliases": {_V1: _V2}, "history_only": {_GONE: "no_family"}}


def _pinned(spec_id: str | None) -> DatasetRequirement:
    return DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
        source_spec_id=spec_id,
    )


@pytest.mark.parametrize(
    ("pin", "moves"),
    [(_V1, {_V1: _V2}), (_V2, {}), (None, {})],
    ids=["aliased", "v2", "unpinned"],
)
def test_a_pin_moves_to_the_dataset_its_id_became(pin: str | None, moves: dict[str, str]) -> None:
    assert canonical_pins([_pinned(pin)], _IDS) == (moves, None)


def test_a_pin_of_a_history_only_dataset_is_refused() -> None:
    moves, refused = canonical_pins([_pinned(_V1), _pinned(_GONE)], _IDS)

    assert moves == {}
    assert refused is not None
    assert refused["code"] == ProblemCode.SOURCE_NOT_OFFERED.value
    assert refused["detail"] == {
        "requirement_id": "aid",
        "spec_id": _GONE,
        "refused": "dataset_history_only",
    }
