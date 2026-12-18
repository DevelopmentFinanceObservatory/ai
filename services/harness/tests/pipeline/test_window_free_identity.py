"""One dataset over two windows is one dataset: `dataset_of` and the prices rules
(`Parts.measures_alike`) leave the window out. A version 1 part's key is the one the
stored price decisions were written under (`harness.db.price_key_rewrite.old_part_key`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.db.price_key_rewrite import old_part_key
from harness.pipeline.prices import Parts
from harness.plan.state.plan_slots import dataset_of
from testkit import identity_v2

_V1 = {"identity_version": "spec1", "stat_var": "NetODA"}

_FRANCE_KENYA = (
    Path(__file__).parents[3] / "data-mcp/tests/fixtures/definitions/resolve_aid_france_kenya.json"
)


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
def test_one_dataset_over_two_windows_is_one_dataset(
    base: dict[str, Any], one: dict[str, Any], other: dict[str, Any]
) -> None:
    first, second = _over(base, one), _over(base, other)

    assert first != second
    assert dataset_of(first) == dataset_of(second)


def test_one_definition_over_two_windows_measures_alike() -> None:
    """A part's measure is read from the version 2 definition on record for it; a
    version 1 identity states none, since dfo-apis' import gives its definition."""
    definitions = {
        "spec_one": identity_v2.edited("no-family", window={"kind": "all"}),
        "spec_other": identity_v2.edited("no-family", window={"kind": "range", "from": 2015}),
    }
    parts = Parts(lambda _: None, lambda _: None, definitions=definitions.get)

    assert parts.measures_alike("spec_one", "spec_other")


def test_a_version_1_part_key_is_the_one_decisions_were_stored_under() -> None:
    """Guards the price decisions persisted under the part key: a version 1 identity's
    key hashes its identity as stated, version marker included. The value is the key
    of the recorded France to Kenya resolve before identities were read through
    `common.apis.identity_view`."""
    spec = json.loads(_FRANCE_KENYA.read_text())["parts"][0]["spec"]

    assert old_part_key(spec["spec_id"], block=spec) == "part_f0d788b793b11f27f8fe8d681f06d746"
