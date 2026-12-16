"""One dataset over two windows, or stated in either identity version, is one dataset:
`dataset_of` and the prices rules (`Parts.measures_alike`) leave the window out, and
`_priceless` and `Series.of` read a version 2 identity as its version 1 equivalent."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from harness.agents.planner.submit.alignment.bases import Series
from harness.pipeline.prices import Parts, _priceless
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


def _v1_equivalent(name: str) -> dict[str, Any]:
    """The version 1 identity of the contract vector `name`: the engine form dfo-apis
    expands it to, under the version 1 marker."""
    return {**identity_v2.engine_form(name), "identity_version": "spec1"}


@pytest.mark.parametrize("name", identity_v2.engine_names())
def test_a_version_2_identity_prices_and_aligns_as_its_version_1_equivalent(name: str) -> None:
    """`_priceless` and `Series.of` read a version 2 identity through its engine view,
    so they answer for it what they answer for the same dataset stated in version 1."""
    v2, v1 = identity_v2.vector(name), _v1_equivalent(name)

    def series(identity: dict[str, Any]) -> Series:
        scope = SimpleNamespace(compiled=SimpleNamespace(identity=identity))
        return Series.of(scope, None)  # ty: ignore[invalid-argument-type] -- reads compiled.identity

    assert _priceless({"definition": {"identity": v2}}) == _priceless(
        {"definition": {"identity": v1}}
    )
    assert series(v2) == series(v1)
