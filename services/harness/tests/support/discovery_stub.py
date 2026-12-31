"""A canned data-mcp for the translator's discovery, with the real servers' schemas.

`test_eval_outcomes.py` runs the translator over the cases of
`fixtures/plan/harness-translator-v1.evalset.json`. It grades what translation does
with what discovery finds, not the search backend, so `search` here answers by
the ask, with dfo-apis' route 4 answer under `SEARCH_ANSWER_META_KEY` as data-mcp's
`search` does (`data_mcp.search.answer_route.answer_result`): one debt service
dataset, one population dataset, one exports dataset, one official development
assistance dataset, two aid candidates, and nothing for anything else. A part naming
"Congo" bare is refused `entity_ambiguous`, with one `edit` alternative per graph node
the word can name, as route 4 refuses it, and a row carrying one of them as its `dcid`
resolves to that node under its graph label. Every other answer names exactly the
entities the search part named -- the role column as it was sent, label as sent,
node as `country/<code>` -- the way the real server resolves what it is asked about, so a plan naming Kenya gets Kenya's
frame and one naming Kenya and Ghana gets both. Its `describe` answers
the real tool's output for the graph's node envelope -- built from the
generated `data_mcp.upstream.graph_wire` models and rendered by the real digest -- for
the countries and stat vars this stub can ever put in an answer, and refuses any
other the way the real server refuses a dcid its graph does not hold (a
spec_id is no graph node, so it is refused too), so a translator cannot
confirm an identifier it invented. That set is fixed rather
than gathered from the answers a run happened to give, so which case ran first
cannot change what `describe` will confirm.

`EvalSurface` reads tool schemas from the real data-mcp and analysis-mcp,
which the capability table is pinned to, and sends discovery calls to the
canned server. It serves dfo-apis' route 6 for each dataset the stub can answer
with (`STORED`), as the process's dfo-apis client from construction until the test
ends, so discovery reads each dataset's definition as it reads one from dfo-apis. The translator never calls `get_data` or a verb, so no other
call reaches either side.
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

# ISO 3166-1 alpha-3 codes for the names the seeded plans send, plus a few a
# live planner drafting its own plan is likely to; `country/<code>` is the ref
# the real server resolves a country to. A name outside the table is an
# entity the stub cannot resolve, answered as no data.
_COUNTRY_CODES = {
    "kenya": "KEN",
    "ghana": "GHA",
    "nigeria": "NGA",
    "ethiopia": "ETH",
    "uganda": "UGA",
    "tanzania": "TZA",
}
# The two graph nodes the bare word "Congo" can name. Search answers a part
# naming it bare with an ambiguity over these, and a row carrying one of
# them as its `dcid` with that node.
_CONGOS = {
    "country/COD": "Democratic Republic of the Congo",
    "country/COG": "Republic of the Congo",
}
# The role column a source resolves an entity under when the part named no
# role. `recipient` because that is what the graph actually answers with for
# an unqualified country, and what the non-eval canned server uses: a stub
# that invents a role no real server emits shows a live model a string it
# would never meet. A population is not about a party to a flow, so its
# countries resolve under `observationAbout`, the column the graph holds them on.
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
    """The entities `part` names, resolved as the real server would.

    Returns `None` when a name is not a country this stub knows, which the
    caller answers as no data rather than inventing a ref for it.
    """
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


# The `/v2` name kind of a party or place on each role column a part sends.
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
    """The `definite` route 4 part describing `dataset_id`, one StatVar `stat_var` serves
    over `_WINDOW`'s years, naming each of `entities` on the column it was sent with and
    `unit` where given."""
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


# Every graph identifier this stub can ever put in an answer. `describe` holds ids to
# this rather than to what the current run happened to search for: the tests
# run every case in one process, so a closure over past answers would let a
# later case describe an id an earlier one named and make the refusal depend on
# case order. The point of the refusal is that an id the stub never emits
# cannot be confirmed, and that holds run to run.
STAT_VARS = frozenset(
    {"DebtServicePaid", "Population", "AidDisbursements", "AidReceived", "OdaReceived", "Exports"}
)
_COUNTRY_NAMES = {
    **{f"country/{code}": name.title() for name, code in _COUNTRY_CODES.items()},
    **_CONGOS,
}
NAMED_IDS = STAT_VARS | {str(_USD["ref"])} | _COUNTRY_NAMES.keys()


def _answer(part: dict[str, Any]) -> dict[str, Any]:
    """A single-part route 4 answer: `part`, carrying its own status."""
    return search_answer(part)


def _no_data(code: str, detail: str) -> dict[str, Any]:
    refusal = {"code": code, "action": "fix", "detail": detail}
    return _refused_part(refusal, names=[])


def _refused_part(refusal: Mapping[str, Any], *, names: list[dict[str, Any]]) -> dict[str, Any]:
    """Route 4's answer whose one part is refused with `refusal`, its sentence the
    refusal's detail."""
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
    """Route 4's answer for a part naming "Congo" bare: refused `entity_ambiguous`, with
    one `edit` alternative per graph node the word can name, restating the ask with every
    bare "Congo" row on that node, since rows sent alike share one identity."""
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
    """The route 4 parts the ask in `variable` finds, over `entities`; empty for anything
    else."""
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
    """The node envelope the Graph API serves for `dcid`, a name this stub can answer with."""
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
    """Build a canned data-mcp whose `describe` knows only the ids this stub can answer with."""
    discovery = FastMCP(name="data-mcp")

    @discovery.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        """Answer by the variable asked about, over the entities the part names."""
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
        """Describe each graph identifier this stub can answer with; refuse any other."""
        unknown = [dcid for dcid in ids if dcid not in NAMED_IDS]
        if unknown:
            return to_tool_result(ToolRefusal.node_not_held(dcids=unknown))
        unique_ids = list(dict.fromkeys(ids))
        outcomes = {dcid: _node(dcid) for dcid in unique_ids}
        # The shape `data_mcp.describe.tool.describe` returns on success: the digest for
        # the model, the dumped envelopes in structured content for code.
        return ToolResult(
            content=render_describe_digest(dcids=ids, outcomes=outcomes),
            structured_content={
                "nodes": [
                    outcomes[dcid].model_dump(mode="json", by_alias=True) for dcid in unique_ids
                ]
            },
        )

    return discovery


# The StatVar each dataset the stub answers with reads.
_STAT_VAR_OF = {
    DEBT_SPEC: "DebtServicePaid",
    POPULATION_SPEC: "Population",
    AID_SPECS[0]: "AidDisbursements",
    AID_SPECS[1]: "AidReceived",
    ODA_SPEC: "OdaReceived",
    EXPORTS_SPEC: "Exports",
}


def _definition(stat_var: str) -> dict[str, Any]:
    """The definition dfo-apis stores for the dataset reading `stat_var`, over
    `_WINDOW`'s years."""
    window = _WINDOW["window"]
    return identity_v2.made(
        family=f"provenance/EvalStub@{stat_var}",
        shape={"measure": stat_var},
        window={"kind": "range", "from": window["start_year"], "to": window["end_year"]},
    )


# Route 6's answer for each dataset the stub can answer with.
STORED = tuple(
    StubDataset(part=described_part(dataset_id, stat_var), definition=_definition(stat_var))
    for dataset_id, stat_var in _STAT_VAR_OF.items()
)


class EvalSurface:
    """Schemas from the real servers, discovery calls to the canned one.

    Each surface gets its own canned server; what `describe` knows is the fixed
    set of ids the stub can answer with, so it does not vary with case order. Each
    also installs route 6 over `STORED` as the process's dfo-apis client, which the
    root conftest resets after the test.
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
