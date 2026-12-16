"""One dataset over two windows is one dataset, in either identity version: `dataset_of`
and the prices rules (`Parts.measures_alike`) leave the window out."""

from __future__ import annotations

from typing import Any

import pytest
from harness.pipeline.prices import Parts
from harness.plan.state.plan_slots import dataset_of
from testkit import identity_v2

_V1 = {"identity_version": "spec1", "stat_var": "NetODA"}


def _over(identity: dict[str, Any], window: dict[str, Any]) -> dict[str, Any]:
    if identity.get("identity_version") == 2:
        return identity_v2.edited("no-family", window=window)
    return {**identity, "requested_window": window}


@pytest.mark.parametrize(
    ("base", "one", "other"),
    [
        (_V1, {"kind": "all"}, {"kind": "range", "start_year": 2015, "end_year": 2020}),
        (identity_v2.vector("no-family"), {"kind": "all"}, {"kind": "range", "from": 2015}),
    ],
    ids=["v1", "v2"],
)
def test_one_dataset_over_two_windows_measures_alike(
    base: dict[str, Any], one: dict[str, Any], other: dict[str, Any]
) -> None:
    first, second = _over(base, one), _over(base, other)
    blocks = {
        "spec_one": {"definition": {"identity": first}},
        "spec_other": {"definition": {"identity": second}},
    }
    parts = Parts(lambda _: None, blocks.get)

    assert first != second
    assert dataset_of(first) == dataset_of(second)
    assert parts.measures_alike("spec_one", "spec_other")
