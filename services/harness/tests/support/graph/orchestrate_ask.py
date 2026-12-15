"""Search stand-ins and reading builders for the orchestrator's ask tests."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.cards.records.text import CandidateReading, SearchReading, WindowReading
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from testkit.harness.data_mcp_definitions import (
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    problem,
)

# Search's answer to "Bilateral plus imputed multilateral aid from France to
# Kenya": gross disbursements in current prices, offering net disbursements.
# The recorded France-Kenya search predates `price_bases`; its tests that need
# open prices carry this hand-written pair.
BOTH_BASES = {
    "price_bases": [
        {"prices": "current", "via": "served"},
        {"prices": "constant", "via": "unit_request"},
    ],
    "unit_conversion": {
        "currencies": [
            {
                "code": "USD",
                "noun": "US dollars",
                "current_years": {"start_year": 2000, "end_year": 2023},
                "constant_years": {"start_year": 2000, "end_year": 2023},
                "base_year_min": 2000,
                "base_year_max": 2023,
            }
        ],
        "default_base_year": 2023,
    },
}


FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)["parts"][0]["spec"]
FRANCE_KENYA["resolved"].update(BOTH_BASES)


FK_GROSS = FRANCE_KENYA["spec_id"]


def open_reading(
    spec_id: str, *, text: str | None = None, other_prices: Sequence[Mapping[str, str]] = ()
) -> dict[str, Any]:
    """A `definite` reading of `spec_id` over 2018 to 2022, as `store_search` keeps it."""
    return SearchReading(
        text=text,
        status="definite",
        spec_id=spec_id,
        window=WindowReading(start=2018, end=2022, source="requested"),
        other_prices=tuple(CandidateReading.model_validate(offer) for offer in other_prices),
    ).model_dump(mode="json")


OTHER = "spec_" + "b" * 32


def _unit_ref(unit: Mapping[str, Any]) -> str:
    """The unit node a `/v2` part names for `unit`, a route 5 `set.unit`."""
    if unit.get("prices") == "constant":
        return f"Constant{unit['currency']}_{unit['base_year']}"
    return f"Currency{unit['currency']}"


def _block_years(block: Mapping[str, Any]) -> tuple[int, int]:
    """The years `block`, a France to Kenya block, asks for: its identity's requested
    window, else 2018 to 2022."""
    window = ((block.get("definition") or {}).get("identity") or {}).get("requested_window")
    if isinstance(window, Mapping) and "start" in window and "end" in window:
        return int(window["start"]), int(window["end"])
    return 2018, 2022


def _block_unit_ref(block: Mapping[str, Any]) -> str:
    """The unit node `block` binds: its identity's unit request, else its served unit."""
    identity = (block.get("definition") or {}).get("identity") or {}
    unit = (identity.get("facets") or {}).get("unit") or {}
    if isinstance(unit.get("request"), Mapping):
        return _unit_ref(unit["request"])
    facet = ((block.get("resolved") or {}).get("facets") or {}).get("unit") or {}
    return str(unit.get("ref") or facet.get("ref") or "CurrencyUSD")


# The units each France to Kenya dataset converts into, as `BOTH_BASES` states them:
# US dollars at current prices and at constant prices over base years 2000 to 2023.
_LISTED_UNITS: tuple[dict[str, Any], ...] = (
    {"currency": "USD", "prices": "current"},
    {"currency": "USD", "prices": "constant", "base_year": 2000},
    {"currency": "USD", "prices": "constant", "base_year": 2023},
)


def _unit_option(dataset_id: str, unit: Mapping[str, Any], *, active: bool) -> dict[str, Any]:
    """The option on a `/v2` part's unit axis for `unit`, as dfo-apis' answer projection
    lists one: its unit on `params.unit` with the noun, and, where not active, the ready
    route 5 edit storing `dataset_id` in it."""
    prices = "Constant " + str(unit["base_year"]) if unit["prices"] == "constant" else "Current"
    option: dict[str, Any] = {
        "relation": "scope",
        "axis": "unit",
        "label": f"{prices} US dollars",
        "active": active,
        "available": True,
        "params": {"unit": {**unit, "noun": "US dollars"}},
    }
    if not active:
        option["edit"] = {"base": dataset_id, "set": {"unit": dict(unit)}}
    return option


def _unit_part(dataset_id: str, *, years: tuple[int, int], unit_ref: str) -> dict[str, Any]:
    """The route 4 part describing `dataset_id` as aid from France to Kenya over `years`,
    in the unit `unit_ref` names, listing each of `_LISTED_UNITS` on its unit axis."""
    part = described_part(dataset_id, AID, rows=years[1] - years[0] + 1, years=years)
    part["names"] = [
        {"kind": "provider", "label": "France", "node": "country/FRA", "about": "origin:"},
        {"kind": "recipient", "label": "Kenya", "node": "country/KEN", "about": "destination:"},
        {"kind": "unit", "label": unit_ref, "node": unit_ref, "role": "asked"},
    ]
    for name in part["names"][:2]:
        name["role"] = "asked"
    part["alternatives"] = [
        _unit_option(dataset_id, unit, active=_unit_ref(unit) == unit_ref) for unit in _LISTED_UNITS
    ]
    return part


class UnitSearch:
    """data-mcp's `resolve_definition` for a part read in another unit, run in process
    (`DataMcpDefinitions`) over dfo-apis' `/v2` routes (`SearchStub`).

    Route 4 describes each France to Kenya dataset held (`hold`): `FK_GROSS`, `OTHER` and
    the net count `FRANCE_KENYA` offers from the start, each over the years its
    block's identity asks for. Route 5 stores each edit of a held dataset setting a unit
    as a dataset of its own, under an id hashing the body (`made`), over its base's
    years in that unit; or refuses it with `refusal` (`{"code", "retry_mode"?}`) as a
    problem, where `refused` (each edit by default) says so.

    `posted` holds each route 5 body, in order, and `search` the routes' own record."""

    def __init__(
        self,
        *,
        refusal: dict[str, object] | None = None,
        refused: Callable[[Mapping[str, Any]], bool] = lambda body: True,
    ) -> None:
        self.refusal = refusal
        self.refused = refused
        self.made: dict[str, str] = {}
        self.search = SearchStub(edits=self._edit)
        self._surface = DataMcpDefinitions(search=self.search)
        self.hold(FRANCE_KENYA)
        self.hold(other_window())

    def hold(self, block: Mapping[str, Any]) -> None:
        """Hold `block`'s dataset, and each other count it offers, for route 4 to
        describe."""
        offered = [
            {**alternative, "definition": dict(alternative["definition"])}
            for alternative in (block.get("resolved") or {}).get("alternative_measures") or ()
        ]
        for one in (block, *offered):
            definition = one.get("definition") or {}
            spec_id = one.get("spec_id") or definition.get("spec_id")
            if spec_id and spec_id not in self.search.datasets:
                part = _unit_part(spec_id, years=_block_years(block), unit_ref=_block_unit_ref(one))
                self.search.hold(StubDataset(part=part, definition={"base": spec_id}))

    @property
    def posted(self) -> list[dict[str, Any]]:
        return self.search.edited()

    def stored(self, body: Mapping[str, Any]) -> str:
        """The id route 5 stored the edit `body` under."""
        return self.made[json.dumps(body, sort_keys=True)]

    def _edit(self, body: Mapping[str, Any]) -> StubDataset | dict[str, Any] | None:
        unit = (body.get("set") or {}).get("unit")
        if not isinstance(unit, Mapping):
            return None
        if self.refusal is not None and self.refused(body):
            retryable = self.refusal.get("retry_mode") == "retry_after_delay"
            return problem(
                503 if retryable else 422,
                str(self.refusal["code"]),
                "retry" if retryable else "fix",
                "Search does not serve this unit here.",
            )
        key = json.dumps(body, sort_keys=True)
        stored = f"spec_{hashlib.sha256(key.encode()).hexdigest()[:32]}"
        self.made[key] = stored
        base = self.search.datasets[str(body["base"])].part["coverage"]
        part = _unit_part(stored, years=(base["from"], base["to"]), unit_ref=_unit_ref(unit))
        return StubDataset(part=part, definition={"base": stored}, made_by=(dict(body),))

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


AID = "aid from France to Kenya"


def other_window() -> dict[str, Any]:
    """The France-Kenya block over 2010 to 2014 under `_OTHER`: the same measure, so
    one unit question covers it beside `_FK_GROSS`."""
    other = copy.deepcopy(FRANCE_KENYA)
    other["spec_id"] = other["definition"]["spec_id"] = OTHER
    other["definition"]["identity"]["requested_window"] = {
        "kind": "range",
        "start": 2010,
        "end": 2014,
    }
    return other
