from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, override

from harness.cards.records.text import SearchReading, WindowReading
from harness.plan.search.answer import entry_block
from harness.plan.search.dataset_definition import CurrencyOption, currency_items
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_DEFINITIONS_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import StubDataset

from ..agents.route5_wholes import minted_id
from ..tools.orchestrator_tools import _UnitSearch, in_unit, oda_dataset, over_window

AID = "aid from France to Kenya"

# Gross disbursements of bilateral ODA, 2018 to 2022, in current US dollars.
FK_DEFINITION: dict[str, Any] = identity_v2.made(
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac2aAidType": "DAC2aAidType206",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
        },
        "stat_type": "measuredValue",
    },
    window={"kind": "range", "from": 2018, "to": 2022},
)
FK_GROSS = minted_id(FK_DEFINITION)
FK_SENTENCE = (
    "France's gross disbursements to Kenya for bilateral ODA, 2018 to 2022. "
    "Current US dollars · OECD DAC2a."
)

FK_NET_DEFINITION: dict[str, Any] = {
    **FK_DEFINITION,
    "shape": {
        **FK_DEFINITION["shape"],
        "slots": {**FK_DEFINITION["shape"]["slots"], "nettingBasis": "Net"},
    },
}
FK_NET = minted_id(FK_NET_DEFINITION)

OTHER, OTHER_DEFINITION = over_window(FK_DEFINITION, (2010, 2014))

_KENYA = {
    "about": "destination:",
    "kind": "recipient",
    "label": "Kenya",
    "node": "country/KEN",
    "origin": "asked",
}


def _years(definition: Mapping[str, Any]) -> tuple[int, int]:
    window = definition["window"]
    return int(window["from"]), int(window["to"])


def _with_part(dataset: StubDataset, part: Mapping[str, Any]) -> StubDataset:
    return StubDataset(
        part=part,
        definition=dataset.definition,
        made_by=dataset.made_by,
        currencies=dataset.currencies,
    )


def _to_kenya(dataset: StubDataset) -> StubDataset:
    names = [name for name in dataset.part["names"] if name.get("kind") != "recipient"]
    return _with_part(dataset, {**dataset.part, "names": [*names, dict(_KENYA)]})


def unit_ref(unit: Mapping[str, Any]) -> str:
    if unit.get("prices") == "constant":
        return f"Constant{unit['currency']}_{unit['base_year']}"
    return f"Currency{unit['currency']}"


def fk_dataset(
    definition: Mapping[str, Any] = FK_DEFINITION,
    *,
    unit: Mapping[str, Any] | None = None,
    served: str = "CurrencyUSD",
) -> StubDataset:
    """The dataset whose definition is `definition`, read in `unit` as route 5 stores it, or served
    in the unit node `served`.
    """
    if unit is None:
        dataset_id = minted_id(definition)
    else:
        dataset_id, definition = in_unit(definition, unit)
        served = unit_ref(unit)
    return _to_kenya(
        oda_dataset(
            dataset_id,
            definition,
            sentence=FK_SENTENCE,
            unit_ref=served,
            provider="country/FRA",
            years=_years(definition),
        )
    )


def _offering_net(dataset: StubDataset) -> StubDataset:
    net = {
        "relation": "measure",
        "axis": "what",
        "label": "net disbursements",
        "dataset": {"id": FK_NET, "href": f"/v2/datasets/{FK_NET}"},
    }
    gross = {
        "kind": "measure",
        "label": "gross disbursements",
        "node": "amount",
        "origin": "assumed",
    }
    part = {
        **dataset.part,
        "names": [*dataset.part["names"], gross],
        "alternatives": [*dataset.part["alternatives"], net],
    }
    return _with_part(dataset, part)


def open_reading(
    spec_id: str,
    *,
    text: str | None = None,
    years: tuple[int, int] = (2018, 2022),
) -> dict[str, Any]:
    return SearchReading(
        text=text,
        status="definite",
        spec_id=spec_id,
        window=WindowReading(start=years[0], end=years[1], source="requested"),
    ).model_dump(mode="json")


class UnitSearch(_UnitSearch):
    def __init__(self, *, refusal: dict[str, Any] | None = None) -> None:
        super().__init__(refusal=refusal)
        self._made: dict[str, str] = {}
        self.hold(_offering_net(fk_dataset()))
        self.hold(fk_dataset(FK_NET_DEFINITION))
        self.hold(fk_dataset(OTHER_DEFINITION))

    @property
    def edits(self) -> list[dict[str, Any]]:
        return self.search.edited()

    def unit_edits(self) -> list[dict[str, Any]]:
        return [body for body in self.edits if (body.get("set") or {}).get("unit")]

    def stored_as(self, body: Mapping[str, Any]) -> str:
        return self._made[json.dumps(body, sort_keys=True)]

    @override
    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        stored = super().__call__(body)
        if isinstance(stored, StubDataset):
            base = self.search.datasets[str(body["base"])]
            if any(name.get("kind") == "recipient" for name in base.part["names"]):
                stored = _to_kenya(stored)
            self._made[json.dumps(body, sort_keys=True)] = stored.id
        return stored

    def searched(self, *datasets: str, text: str | None = AID) -> dict[str, Any]:
        held = [self.search.datasets[one] for one in datasets]
        return {
            ORCHESTRATOR_SPECS_KEY: {one.id: entry_block(one.part) for one in held},
            ORCHESTRATOR_DEFINITIONS_KEY: {one.id: dict(one.definition) for one in held},
            ORCHESTRATOR_CURRENCIES_KEY: {
                one.id: currency_items(
                    tuple(CurrencyOption.model_validate(item) for item in one.currencies)
                )
                for one in held
                if one.currencies
            },
            ORCHESTRATOR_SEARCHES_KEY: [
                open_reading(
                    one.id,
                    text=text,
                    years=(one.part["coverage"]["from"], one.part["coverage"]["to"]),
                )
                for one in held
            ],
        }
