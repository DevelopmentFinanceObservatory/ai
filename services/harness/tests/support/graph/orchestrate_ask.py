"""Search stand-ins and reading builders for the orchestrator's ask tests."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from harness.cards.records.text import CandidateReading, SearchReading, WindowReading
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult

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


class UnitSearch:
    """data-mcp's `resolve_definition` for a unit answer: each identity posted
    is answered with the France-Kenya block under the posted spec_id and
    identity, or refused with `refusal`."""

    def __init__(self, *, refusal: dict[str, object] | None = None) -> None:
        self.refusal = refusal
        self.posted: list[dict[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        del op, on_progress
        self.posted.append(dict(arguments))
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=self.refusal, text="refused")
        spec = copy.deepcopy(FRANCE_KENYA)
        spec["spec_id"] = arguments["spec_id"]
        spec["definition"] = {
            **spec["definition"],
            "spec_id": arguments["spec_id"],
            "identity": arguments["identity"],
        }
        part = {"status": "definite", "variable_text": arguments["spec_id"], "spec": spec}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: {"parts": [part]}})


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
