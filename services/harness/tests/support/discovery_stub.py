"""A canned data-mcp for the translator's discovery, with the real servers' schemas.

`search` answers by the ask, with one dataset a subject and two aid candidates, and resolves exactly
the entities the part named. A bare "Congo" is refused `entity_ambiguous`, as route 4 refuses it.
`describe` confirms only the fixed ids this stub can answer with and refuses a spec_id, as the real
server does.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from analysis_mcp.server import mcp as analysis_mcp
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import set_record_lookup
from data_mcp.describe.digest import render_describe_digest
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.search.answer_route import answer_result
from data_mcp.server import mcp as data_mcp
from data_mcp.upstream.graph_wire import (
    CountryNode,
    PlaceBlock,
    StatVarBlock,
    StatVarNode,
    UnitBlock,
    UnitNode,
    VariableDefinition,
)
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.host.surface import child_executor
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import (
    IMPORT_PRINCIPAL,
    SearchStub,
    StubDataset,
    described_part,
)
from testkit.stub_transport import StubTransport
from testkit.v2_contract import search_answer

DEBT_SPEC = "spec_" + "d" * 32
POPULATION_SPEC = "spec_" + "9" * 32
AID_SPECS = ("spec_" + "b" * 32, "spec_" + "c" * 32)
ODA_SPEC = "spec_" + "e" * 32
EXPORTS_SPEC = "spec_" + "a" * 32

# ISO 3166-1 alpha-3 codes of the places plans send. A name outside the table is answered as no
# data.
_COUNTRY_CODES = {
    "kenya": "KEN",
    "ghana": "GHA",
    "nigeria": "NGA",
    "ethiopia": "ETH",
    "uganda": "UGA",
    "tanzania": "TZA",
}
_CONGOS = {
    "country/COD": "Democratic Republic of the Congo",
    "country/COG": "Republic of the Congo",
}
# `recipient` is what the graph answers with for an unqualified country. A population is not about a
# party to a flow, so its countries resolve under `observationAbout`.
_UNROLED = "recipient"
_POPULATION_UNROLED = "observationAbout"
_POPULATION = re.compile(r"\b(population|people|inhabitants)\b")
_USD = {"ref": "USD", "label": "US dollars"}
_WINDOW = {
    "kind": "exact",
    "has_data": True,
    "observation_count": 30,
    "window": {"start_year": 2010, "end_year": 2024},
}


def _resolved_entities(part: Mapping[str, Any], *, unroled: str) -> list[dict[str, str]] | None:
    resolved: list[dict[str, str]] = []
    for entity in part.get("entities", []):
        text = str(entity.get("text", "")).strip()
        role = str(entity.get("role") or unroled)
        dcid = entity.get("dcid")
        if dcid in _CONGOS:
            resolved.append({"role": role, "label": _CONGOS[dcid], "ref": dcid})
            continue
        code = _COUNTRY_CODES.get(text.casefold())
        if code is None:
            return None
        resolved.append({"role": role, "label": text, "ref": f"country/{code}"})
    return resolved


def _about(entities: list[dict[str, str]]) -> str:
    return " and ".join(entity["label"] for entity in entities) or "all countries"


_NAME_KINDS = {
    "donor": "provider",
    "provider": "provider",
    "origin": "provider",
    "recipient": "recipient",
    "destination": "recipient",
    "debtor": "debtor",
    "creditor": "creditor",
}


def _part(
    dataset_id: str,
    sentence: str,
    stat_var: str,
    unit: dict[str, Any] | None,
    entities: list[dict[str, str]],
) -> dict[str, Any]:
    del stat_var  # A route 4 part names its dataset, not the StatVar it reads.
    names = [
        {
            "about": f"{entity['role']}:",
            "kind": _NAME_KINDS.get(entity["role"], "place"),
            "label": entity["label"],
            "node": entity["ref"],
            "origin": "asked",
        }
        for entity in entities
    ]
    if unit is not None:
        names.append(
            {"about": "unit:", "kind": "unit", "label": unit["label"], "node": unit["ref"]}
            | {"origin": "assumed"}
        )
    window = _WINDOW["window"]
    return {
        "index": 0,
        "status": "definite",
        "dataset": {"id": dataset_id, "href": f"/v2/datasets/{dataset_id}"},
        "sentence": sentence,
        "coverage": {
            "kind": _WINDOW["kind"],
            "from": window["start_year"],
            "to": window["end_year"],
            "rows": _WINDOW["observation_count"],
        },
        "members": {"count": 1, "exact": True, "served": 1},
        "names": names,
        "alternatives": [],
        "warnings": [],
    }


# Every identifier this stub can answer with. A set gathered from past answers would make a refusal
# by `describe` depend on case order, since every case runs in one process.
STAT_VARS = frozenset(
    {"DebtServicePaid", "Population", "AidDisbursements", "AidReceived", "OdaReceived", "Exports"}
)
_COUNTRY_NAMES = {
    **{f"country/{code}": name.title() for name, code in _COUNTRY_CODES.items()},
    **_CONGOS,
}
NAMED_IDS = STAT_VARS | {str(_USD["ref"])} | _COUNTRY_NAMES.keys()


def _answer(part: dict[str, Any]) -> dict[str, Any]:
    return search_answer(part)


def _no_data(code: str, detail: str) -> dict[str, Any]:
    refusal = {"code": code, "action": "fix", "detail": detail}
    return _refused_part(refusal, names=[])


def _refused_part(refusal: Mapping[str, Any], *, names: list[dict[str, Any]]) -> dict[str, Any]:
    detail = refusal["detail"]
    return _answer(
        {
            "index": 0,
            "status": "no_data",
            "sentence": detail,
            "tokens": [{"kind": "text", "text": detail, "segment": "refusal"}],
            "names": names,
            "refusal": refusal,
        }
    )


def _bare_congo(entity: Mapping[str, Any]) -> bool:
    return str(entity.get("text", "")).strip().casefold() == "congo" and not entity.get("dcid")


def _congo_ambiguous(part: Mapping[str, Any]) -> dict[str, Any]:
    """Route 4's refusal of a bare "Congo", one `edit` alternative per graph node. Each restates the
    ask with every bare row on that node, since rows sent alike share one identity.
    """
    sent = list(part.get("entities", []))
    alternatives = [
        {
            "relation": "edit",
            "label": label,
            "ask": {
                "parts": [
                    {
                        "text": part.get("variable"),
                        "entities": [
                            {"text": row.get("text"), "role": row.get("role"), "node": ref}
                            if _bare_congo(row)
                            else dict(row)
                            for row in sent
                        ],
                    }
                ]
            },
        }
        for ref, label in _CONGOS.items()
    ]
    names = [
        {
            "kind": _NAME_KINDS.get(str(row.get("role")), "place"),
            "label": "Congo",
            "origin": "asked",
        }
        for row in sent
        if _bare_congo(row)
    ]
    refusal = {
        "code": "entity_ambiguous",
        "action": "fix",
        "detail": '"Congo" matches more than one entity. Be more specific.',
        "alternatives": alternatives,
    }
    return _refused_part(refusal, names=names)


def _parts_for(variable: str, entities: list[dict[str, str]]) -> list[dict[str, Any]]:
    about = _about(entities)
    if re.search(r"\bofficial development assistance\b", variable):
        return [
            _part(
                ODA_SPEC,
                f"official development assistance received by {about}",
                "OdaReceived",
                _USD,
                entities,
            )
        ]
    if re.search(r"\bexports?\b", variable):
        return [
            _part(
                EXPORTS_SPEC,
                f"exports of goods and services by {about}",
                "Exports",
                _USD,
                entities,
            )
        ]
    # Whole words: "paid" is not "aid".
    if re.search(r"\b(aid|disbursements?)\b", variable):
        return [
            _part(
                AID_SPECS[0],
                f"gross aid disbursements received by {about} (OECD DAC)",
                "AidDisbursements",
                _USD,
                entities,
            ),
            _part(
                AID_SPECS[1],
                f"aid received by {about}, all donors (UN)",
                "AidReceived",
                _USD,
                entities,
            ),
        ]
    if _POPULATION.search(variable):
        return [
            _part(POPULATION_SPEC, f"total population of {about}", "Population", None, entities)
        ]
    if re.search(r"\bdebt\b", variable):
        return [
            _part(
                DEBT_SPEC,
                f"external debt service paid by {about}, 2010 to 2024",
                "DebtServicePaid",
                _USD,
                entities,
            )
        ]
    return []


def _node(dcid: str) -> CountryNode | StatVarNode | UnitNode:
    if dcid in _COUNTRY_NAMES:
        return CountryNode(
            ref=dcid,
            links={},
            built_from={"code_index": "eval-stub"},
            kind="country",
            label=_COUNTRY_NAMES[dcid],
            types=["Country"],
            description=None,
            gaps=[],
            country=PlaceBlock(contained_in=[], membership=None),
        )
    if dcid in STAT_VARS:
        return StatVarNode(
            ref=dcid,
            links={},
            built_from={"code_index": "eval-stub"},
            kind="stat_var",
            label=dcid,
            types=["StatisticalVariable"],
            description=f"{dcid}, as the graph defines it.",
            gaps=["stat_var.availability"],
            stat_var=StatVarBlock(
                availability=None,
                definition=VariableDefinition(
                    constraints=[],
                    definitions=[],
                    measure=None,
                    measured_property=None,
                    population_type=None,
                    roles=["observationAbout"],
                    source_indicator_codes=[],
                    stat_type=None,
                ),
            ),
        )
    return UnitNode(
        ref=dcid,
        links={},
        built_from={"code_index": "eval-stub"},
        kind="unit",
        label=str(_USD["label"]),
        types=["UnitOfMeasure"],
        description=None,
        gaps=[],
        unit=UnitBlock(
            changes_magnitude=False,
            currency="USD",
            currency_noun=str(_USD["label"]),
            price_basis=None,
            unit_class="currency",
        ),
    )


def make_discovery() -> FastMCP:
    discovery = FastMCP(name="data-mcp")

    @discovery.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        part = parts[0]
        variable = str(part.get("variable", "")).casefold()
        unroled = _POPULATION_UNROLED if _POPULATION.search(variable) else _UNROLED
        entities = _resolved_entities(part, unroled=unroled)
        if any(_bare_congo(entity) for entity in part.get("entities", [])):
            answer = _congo_ambiguous(part)
        elif entities is None:
            answer = _no_data(
                "entity_not_resolved", "an entity named is not a country this graph holds"
            )
        else:
            found = _parts_for(variable, entities)
            if not found:
                answer = _no_data("variable_not_resolved", "no series matches the ask")
            elif len(found) == 1:
                answer = _answer(found[0])
            else:
                candidates = [
                    {"dataset": one["dataset"], "sentence": one["sentence"]} for one in found
                ]
                answer = _answer(
                    {
                        "index": 0,
                        "status": "candidates",
                        "question": variable,
                        "names": [],
                        "candidates": candidates,
                        "candidates_total": len(candidates),
                    }
                )
        return answer_result(answer, descriptions={})

    @discovery.tool(name="describe")
    async def describe(ids: list[str]) -> ToolResult:
        unknown = [dcid for dcid in ids if dcid not in NAMED_IDS]
        if unknown:
            return to_tool_result(ToolRefusal.node_not_held(dcids=unknown))
        unique_ids = list(dict.fromkeys(ids))
        outcomes = {dcid: _node(dcid) for dcid in unique_ids}
        return ToolResult(
            content=render_describe_digest(dcids=ids, outcomes=outcomes),
            structured_content={
                "nodes": [
                    outcomes[dcid].model_dump(mode="json", by_alias=True) for dcid in unique_ids
                ]
            },
        )

    return discovery


_STAT_VAR_OF = {
    DEBT_SPEC: "DebtServicePaid",
    POPULATION_SPEC: "Population",
    AID_SPECS[0]: "AidDisbursements",
    AID_SPECS[1]: "AidReceived",
    ODA_SPEC: "OdaReceived",
    EXPORTS_SPEC: "Exports",
}


def _definition(stat_var: str) -> dict[str, Any]:
    window = _WINDOW["window"]
    return identity_v2.made(
        family=f"provenance/EvalStub@{stat_var}",
        shape={"measure": stat_var},
        window={"kind": "range", "from": window["start_year"], "to": window["end_year"]},
    )


STORED = tuple(
    StubDataset(part=described_part(dataset_id, stat_var), definition=_definition(stat_var))
    for dataset_id, stat_var in _STAT_VAR_OF.items()
)


class EvalSurface:
    """Schemas from the real servers, discovery calls to the canned one. It installs route 6 over
    `STORED` as the process's dfo-apis client, which the root conftest resets after the test.
    """

    def __init__(self) -> None:
        self._schemas = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        self._discovery = ParentSurface(servers=(make_discovery(),), executor=child_executor)
        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test",
                transport=StubTransport(SearchStub(STORED), apis="http://apis.test"),
                max_attempts=1,
                live_refresh_principal=IMPORT_PRINCIPAL,
            )
        )

    async def list_tools(self) -> list[ToolSchema]:
        return await self._schemas.list_tools()

    async def call_tool(self, *, op: str, arguments: Mapping[str, object]) -> ToolCallResult:
        return await self._discovery.call_tool(op=op, arguments=arguments)
