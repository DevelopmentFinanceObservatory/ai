"""Seed-resolution test constants and search seeds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from testkit import identity_v2
from testkit.harness.data_mcp_definitions import StubDataset, recorded_part

# The answer dfo-apis served for gross ODA to Kenya and to Ghana: two definite CRS parts.
_RECORDED = "search-sources-offered.exchanges_2_response_json"

KENYA_ID = "spec_ae0889d04799d6ab26f656af3ecba6f0"
GHANA_ID = "spec_e0b88efd4d93e87aa32a40f3fd385a54"


def _crs_definition(recipient: str) -> dict[str, Any]:
    """A route 6 definition of gross ODA to `recipient` from every provider, 1973 to 2024."""
    return identity_v2.made(
        shape={"measure": "amount", "population_type": "ODA"},
        roles={"recipient": [recipient]},
        open_roles=["provider"],
        window={"kind": "range", "from": 1973, "to": 2024},
        facets={"provenance": "provenance/OECDCreditorReportingSystem"},
    )


# Gross ODA disbursements to Kenya from 86 providers, as dfo-apis described it, with the
# definition route 6 stores for it; Ghana's beside it.
KENYA = StubDataset(
    part=recorded_part(_RECORDED, KENYA_ID), definition=_crs_definition("country/KEN")
)
GHANA = StubDataset(
    part=recorded_part(_RECORDED, GHANA_ID), definition=_crs_definition("country/GHA")
)


QUESTION = "top 5 donors of education aid"


RANK = {"verb": "rank", "phrase": "top 5 donors", "over": "origin"}


def seeds(
    datasets: Sequence[StubDataset | Mapping[str, Any]],
    operations: Sequence[Mapping[str, Any]] = (RANK,),
) -> list[dict[str, Any]]:
    """`seed_spec` handing over `datasets`, each as the browser posts it
    (`StubDataset.seed` with `operations` as its steps, or a seed as given, with
    `operations`)."""
    return [
        {**dataset.seed, "steps": [step(operation) for operation in operations]}
        if isinstance(dataset, StubDataset)
        else {**dataset, "operations": list(operations)}
        for dataset in datasets
    ]


def step(operation: Mapping[str, Any]) -> dict[str, Any]:
    """`operation`, a seed operation, as a `/v2` part states it: a step, whose
    `period` is the operation's `target_year`."""
    moved = {key: value for key, value in operation.items() if key != "target_year"}
    if "target_year" in operation:
        moved["period"] = operation["target_year"]
    return moved
