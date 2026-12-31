"""The orchestrator tools' fake executor and search, and the recorded parts
the tools tests and the Studio price and unit tests share."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, override

from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import set_record_lookup
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.refusals.codes import ToolErrorCode
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.state.plan_slots import (
    current_earlier_blocks,
    current_recorded_identity,
    dataset_window,
)
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.slots.frames import PlanStepRef
from harness.turn.slots.keys import ORCHESTRATOR_PRIOR_LEDGER_KEY
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import (
    IMPORT_PRINCIPAL,
    DataMcpDefinitions,
    StubDataset,
    described_part,
    price_edit,
    problem,
)
from testkit.stub_transport import StubTransport

from .. import drawn_cards
from ..agents.route5_wholes import (
    Route5Edits,
    described,
    edited_definition,
    minted_id,
    stored_definition,
)

SPEC_LIFE = "spec_" + "b" * 32
REF = {"spec_id": SPEC_LIFE, "content_version": "cv_1"}
VIEW = {"dimensions": [{"name": "observationAbout", "values": ["country/NGA"], "plural": False}]}
# The one series every chart of `FakeExecutor` draws.
NIGERIA = {"country/NGA": {"2000": 47.2, "2010": 50.9, "2024": 54.5}}


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.landed: list[dict[str, Any]] = []
        # The plan step each landed card's frame was registered from.
        self.landed_steps: list[PlanStepRef | None] = []
        # The spec_id each landed card's frame was fetched by.
        self.landed_parts: list[str | None] = []
        # The component every write answers with: a line chart of `NIGERIA`.
        self.written = drawn_cards.write_reply(
            drawn_cards.chart("line_chart", NIGERIA), drawn_cards.stored(NIGERIA)
        )

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        self.calls.append((tool, args))
        if tool == "get_data":
            if args["spec_id"] == "spec_refused":
                return {
                    "outcome": "refusal",
                    "refusal": {"code": "over_ceiling", "message": "too big"},
                }
            if args["spec_id"] == "spec_unexplained":
                return {"outcome": "refusal", "refusal": {"code": "over_ceiling"}}
            if "breakdown" in args:
                return {
                    "outcome": "refusal",
                    "refusal": {
                        "code": ToolErrorCode.CAPABILITY_UNAVAILABLE.value,
                        "message": "The 'breakdown' option isn't live.",
                    },
                }
            return {"outcome": "ok", "frame_refs": [REF], "summary": "64 observations"}
        if tool == "describe_frame":
            return {"outcome": "ok", "view": VIEW}
        return (
            self.described()
            if tool == "describe_component"
            else {"outcome": "ok", "component": self.written}
        )

    def described(self) -> dict[str, Any]:
        """The written card read back, as presentation-mcp's
        `describe_component` gives its head revision."""
        return {
            "outcome": "ok",
            "frame_refs": [],
            "component_body": {
                "component_id": self.written["component_id"],
                "revision": self.written["revision"],
                "fact_summary": self.written["fact_summary"],
                "warnings": self.written.get("warnings"),
            },
            "resolved_payload": self.written["payload"],
        }

    def land_component(
        self,
        component: dict[str, Any],
        *,
        plan_step: PlanStepRef | None = None,
        part: str | None = None,
    ) -> None:
        self.landed.append(component)
        self.landed_steps.append(plan_step)
        self.landed_parts.append(part)


def _resolver(digest: dict[str, Any] | Exception):
    async def resolve(**kwargs: Any) -> dict[str, Any]:
        resolve.calls.append(kwargs)
        if isinstance(digest, Exception):
            raise digest
        return digest

    resolve.calls = []
    return resolve


# Search's answer to "Bilateral plus imputed multilateral aid from France to
# Kenya": gross disbursements, one indicator, offering net disbursements.
FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)


FRANCE_KENYA_NET = "spec_c67524ce5da3bfd4d94994a76c560b28"


def _net_family_envelope() -> dict[str, Any]:
    """Search's answer for the net count's definition: a family of two
    indicators summable over the type of finance, unlike the elected gross
    count's one, offering the gross count back."""
    spec = copy.deepcopy(FRANCE_KENYA["parts"][0]["spec"])
    (net,) = spec["resolved"]["alternative_measures"]
    spec["resolved"]["alternative_measures"] = [
        {**net, "definition": spec["definition"], "label": "gross disbursements"}
    ]
    spec["spec_id"] = FRANCE_KENYA_NET
    spec["definition"] = net["definition"]
    spec["resolved"]["measure_label"] = "net disbursements"
    spec["resolved"]["stat_vars"].update(member_count=2, served_count=2)
    spec["resolved"]["inapplicable_slots"] = []
    for slot in spec["resolved"]["slots"]:
        if slot["binding"]["kind"] == "unbound":
            slot["summable"] = True
    return {
        "status": "resolved",
        "parts": [{"status": "definite", "variable_text": "aid", "spec": spec}],
    }


def described_block(block: Mapping[str, Any]) -> dict[str, Any]:
    """The route 4 part describing the dataset of `block`, a resolve spec block, as
    `described` reads it, naming the measure the block elects (`measure_label`) and
    offering each other measure it lists (`alternative_measures`) as a `measure`
    alternative on that measure's axis."""
    part = described(block)
    resolved = block.get("resolved") or {}
    if label := resolved.get("measure_label"):
        part["names"].append(
            {"kind": "measure", "label": label, "node": "amount", "origin": "assumed"}
        )
    for offered in resolved.get("alternative_measures") or ():
        offered_id = offered["definition"]["spec_id"]
        part["alternatives"].append(
            {
                "relation": "measure",
                "axis": offered.get("axis") or "what",
                "label": offered["label"],
                "dataset": {"id": offered_id, "href": f"/v2/datasets/{offered_id}"},
            }
        )
    return part


def describing(*envelopes: Mapping[str, Any]) -> DataMcpDefinitions:
    """data-mcp's `resolve_definition` over route 4 describing the dataset of each part
    of `envelopes`, resolve envelopes, as `described_block` reads its spec, with route 6
    storing it (`stored_definition`)."""
    return DataMcpDefinitions(
        served=[
            StubDataset(
                part=described_block(part["spec"]), definition=stored_definition(part["spec"])
            )
            for envelope in envelopes
            for part in envelope["parts"]
        ]
    )


# The definition dfo-apis stores for US total ODA, net disbursements of official
# development assistance from the United States, 2010 to 2023, served in current US
# dollars (route 6), and the id it stores it under.
US_TOTAL_DEFINITION: dict[str, Any] = identity_v2.made(
    family="provenance/OECDDAC1@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["country/USA"]},
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac1AidType": "DAC1AidType1010",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Net",
        },
        "stat_type": "measuredValue",
    },
    window={"from": 2010, "kind": "range", "to": 2023},
)
_US_TOTAL_ID = "spec_0aca559d012e59097f96e6052e97c2ce"
US_TOTAL_SENTENCE = (
    "USA's net disbursements for official development assistance, 2010 to 2023. "
    "Current US dollars · OECD DAC1."
)


# US bilateral ODA, the same flow over the same years with the bilateral aid type.
US_BILATERAL_DEFINITION: dict[str, Any] = {
    **US_TOTAL_DEFINITION,
    "shape": {
        **US_TOTAL_DEFINITION["shape"],
        "slots": {**US_TOTAL_DEFINITION["shape"]["slots"], "dac1AidType": "DAC1AidType1015"},
    },
}
US_BILATERAL_ID = "spec_89401d90207efbb3bfb94d8d09009ea8"
US_BILATERAL_SENTENCE = (
    "USA's net disbursements for bilateral ODA, 2010 to 2023. Current US dollars · OECD DAC1."
)


_TREND = {"window": {"kind": "range", "start_year": 2010, "end_year": 2022}}


_CONSTANT_2022 = {"currency": "USD", "prices": "constant", "base_year": 2022}


_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}


# The base years dfo-apis converts US dollar flows to constant prices at, and the one an
# unnamed base year completes to.
_BASE_YEARS = {"from": 1960, "to": 2025}
_DEFAULT_BASE_YEAR = 2024


def _unit_ref(unit: Mapping[str, Any]) -> str:
    """The unit node a `/v2` part names for `unit`, a route 5 `set.unit`."""
    if unit.get("prices") == "constant":
        return f"Constant{unit['currency']}_{unit['base_year']}"
    return f"Currency{unit['currency']}"


def oda_part(
    dataset_id: str,
    *,
    sentence: str = US_TOTAL_SENTENCE,
    unit_ref: str = "CurrencyUSD",
    provider: str = "country/USA",
    years: tuple[int, int] = (2010, 2023),
) -> dict[str, Any]:
    """The route 4 part describing `dataset_id` with `sentence` over `years`, one
    StatVar it serves, its unit the node `unit_ref` names and its provider `provider`,
    listing on its unit axis the unit it is served in, then current and constant 2024
    US dollars where it is served in neither (`_unit_rows`)."""
    part = described_part(dataset_id, sentence, rows=years[1] - years[0] + 1, years=years)
    part["members"] = {"count": 1, "exact": True, "served": 1}
    label = provider.removeprefix("country/")
    part["names"] = [
        {
            "about": "origin:",
            "kind": "provider",
            "label": label,
            "node": provider,
            "origin": "asked",
        },
        {"about": "unit:", "kind": "unit", "label": unit_ref, "node": unit_ref, "origin": "asked"},
    ]
    part["alternatives"] = _unit_rows(dataset_id, unit_ref)
    return part


def us_total_part(
    dataset_id: str, *, unit_ref: str = "CurrencyUSD", provider: str = "country/USA"
) -> dict[str, Any]:
    """`oda_part` describing `dataset_id` as US total ODA, 2010 to 2023, in the unit
    `unit_ref` names, from `provider`."""
    return oda_part(dataset_id, unit_ref=unit_ref, provider=provider)


def _ref_unit(unit_ref: str) -> dict[str, Any]:
    """The unit a unit node `unit_ref` names, as a route 5 `set.unit` states it
    (`_unit_ref` read back)."""
    if unit_ref.startswith("Constant"):
        currency, _, year = unit_ref.removeprefix("Constant").partition("_")
        return {"currency": currency, "prices": "constant", "base_year": int(year)}
    return {"currency": unit_ref.removeprefix("Currency"), "prices": "current"}


def _unit_rows(dataset_id: str, unit_ref: str) -> list[dict[str, Any]]:
    """The unit options route 4 lists on a US dollar series served in the unit
    `unit_ref` names, as dfo-apis' answer projection lists them: the served unit first
    and active, then current and constant 2024 US dollars, each other one with the
    ready route 5 edit storing the dataset in it. None where `unit_ref` names no
    currency."""
    if not re.fullmatch(r"Currency[A-Z]{3}|Constant[A-Z]{3}_\d{4}", unit_ref):
        return []
    served = _ref_unit(unit_ref)
    offered = [served] + [
        unit
        for unit in ({"currency": "USD", "prices": "current"}, _CONSTANT_2024)
        if unit != served
    ]
    rows = []
    for unit in offered:
        label = (
            f"Constant {unit['base_year']} US dollars"
            if unit["prices"] == "constant"
            else "Current US dollars"
        )
        row: dict[str, Any] = {
            "relation": "scope",
            "axis": "unit",
            "label": label,
            "active": unit is served,
            "available": True,
            "params": {"unit": {**unit, "noun": "US dollars"}},
        }
        if unit is not served:
            row["edit"] = {"base": dataset_id, "set": {"unit": dict(unit)}}
        rows.append(row)
    return rows


def _usd_currency(
    dataset_id: str, unit_ref: str, *, years: tuple[int, int] = (2010, 2023)
) -> dict[str, Any]:
    """Route 7's `axis=currency` item for US dollars of `dataset_id`, served in the unit
    `unit_ref` names over `years`: the price basis in force active with no edit, the
    other with the ready route 5 edit storing the dataset in it, constant prices over
    `_BASE_YEARS`, completing an unnamed base year to `_DEFAULT_BASE_YEAR`."""
    served = _ref_unit(unit_ref)
    current = {"currency": "USD", "prices": "current"}
    constant = {"currency": "USD", "prices": "constant", "base_year": _DEFAULT_BASE_YEAR}

    def basis(unit: Mapping[str, Any]) -> dict[str, Any]:
        active = served["prices"] == unit["prices"]
        return {"coverage": {"from": years[0], "to": years[1]}, "active": active}

    return {
        "id": "USD",
        "label": "US dollars",
        "current": basis(current),
        "constant": {
            **basis(constant),
            "base_years": [dict(_BASE_YEARS)],
            "base_year": _DEFAULT_BASE_YEAR,
        },
        "edits": [
            price_edit(prices, {"base": dataset_id, "set": {"unit": unit}})
            for prices, unit in (("current", current), ("constant", constant))
            if served["prices"] != prices
        ],
    }


def oda_dataset(
    dataset_id: str,
    definition: Mapping[str, Any],
    *,
    sentence: str = US_TOTAL_SENTENCE,
    unit_ref: str = "CurrencyUSD",
    provider: str = "country/USA",
    years: tuple[int, int] = (2010, 2023),
    made_by: tuple[Mapping[str, Any], ...] = (),
) -> StubDataset:
    """The `/v2` dataset `dataset_id` whose definition is `definition`: described as
    `oda_part` states it, and converting to US dollars as `_usd_currency` lists them."""
    return StubDataset(
        part=oda_part(
            dataset_id, sentence=sentence, unit_ref=unit_ref, provider=provider, years=years
        ),
        definition=dict(definition),
        made_by=made_by,
        currencies=(_usd_currency(dataset_id, unit_ref, years=years),),
    )


def _set_on(
    definition: Mapping[str, Any], edit_set: Mapping[str, Any], clear: Sequence[str] = ()
) -> dict[str, Any]:
    """The definition route 5 stores for the edit setting `edit_set` and clearing the
    paths `clear` names on a dataset whose definition is `definition`, as the contract's
    `DefinitionSet` states it: `roles` and `facets` merge by key, `window` and `unit`
    replace the base's whole, and a cleared `roles.X`, `facets.X` or `open_roles.X`
    returns to unstated."""
    whole = {key: value for key, value in edit_set.items() if key not in _MERGED}
    edited = edited_definition(definition, whole)
    for member in _MERGED:
        if added := edit_set.get(member):
            edited[member] = {**(definition.get(member) or {}), **added}
    for path in clear:
        member, key = path.split(".", 1)
        if member == "open_roles":
            edited["open_roles"] = [r for r in edited.get("open_roles") or () if r != key]
        else:
            edited[member] = {k: v for k, v in (edited.get(member) or {}).items() if k != key}
    return edited


# The members of a route 5 `set` that merge into the base's by key.
_MERGED = ("roles", "facets")


def in_unit(definition: Mapping[str, Any], unit: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The id and definition of the dataset route 5 stores for `definition` read in
    `unit` (`edited_definition`), one id per definition (`minted_id`)."""
    edited = edited_definition(definition, {"unit": unit})
    return minted_id(edited), edited


def over_window(
    definition: Mapping[str, Any], years: tuple[int, int]
) -> tuple[str, dict[str, Any]]:
    """The id and definition of the dataset route 5 stores for `definition` over
    `years`."""
    window = {"kind": "range", "from": years[0], "to": years[1]}
    edited = edited_definition(definition, {"window": window})
    return minted_id(edited), edited


# US total ODA in constant 2022 US dollars, a dataset of its own (`in_unit`).
US_TOTAL_2022_ID, US_TOTAL_2022_DEFINITION = in_unit(US_TOTAL_DEFINITION, _CONSTANT_2022)


class _UnitSearch(Route5Edits):
    """data-mcp's `resolve_definition` for a part read in another unit, run in process
    (`DataMcpDefinitions`) over dfo-apis' `/v2` routes (`SearchStub`), which also serve
    the process's own reads of dfo-apis (`set_record_lookup`) from construction until
    the test ends.

    The routes hold US total ODA (`_US_TOTAL_ID`) and its copy in constant 2022 US
    dollars (`US_TOTAL_2022_ID`), and each dataset a test holds (`hold`). Route 5 stores
    each edit setting a window, a unit, roles or facets on a held dataset, and clearing
    what it names, as the definition it makes (`_set_on`), one id per definition
    (`minted_id`), described as `oda_part` describes its base, in the unit it sets, else
    its base's, over the years its window keeps, with route 7 listing US dollars for it in that unit, and answers each other
    edit as `Route5Edits` does; or refuses an edit setting a unit with `refusal` (`{"code", "retryable"?}`) as
    a problem, where `refuses` says so of the definition it would store (each, unset). A
    call raises `raises` before reaching data-mcp.

    `posted` holds each call's arguments, `stored` the id route 5 stored for each edit,
    in order, and `search` the routes' own record (`SearchStub.posted`)."""

    def __init__(
        self, *, refusal: dict[str, Any] | None = None, raises: Exception | None = None
    ) -> None:
        super().__init__()
        self.refusal = refusal
        self.refuses: Callable[[Mapping[str, Any]], bool] | None = None
        self.raises = raises
        self.stored: list[str] = []
        self._surface = DataMcpDefinitions(search=self.search)
        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test",
                transport=StubTransport(self.search, apis="http://apis.test"),
                max_attempts=1,
                live_refresh_principal=IMPORT_PRINCIPAL,
            )
        )
        self.hold(oda_dataset(_US_TOTAL_ID, US_TOTAL_DEFINITION))
        self.hold(
            oda_dataset(
                US_TOTAL_2022_ID,
                US_TOTAL_2022_DEFINITION,
                sentence=US_TOTAL_SENTENCE.replace("Current", "Constant 2022"),
                unit_ref=_unit_ref(_CONSTANT_2022),
            )
        )

    def hold(self, dataset: StubDataset) -> str:
        """Hold `dataset` for the routes to serve. Returns its id."""
        self.search.hold(dataset)
        return dataset.id

    def definition(self, dataset_id: str) -> dict[str, Any]:
        """The definition route 6 serves for the held dataset `dataset_id`."""
        return dict(self.search.datasets[dataset_id].definition)

    def would_store(self, dataset_id: str, edit_set: Mapping[str, Any]) -> dict[str, Any]:
        """The definition an edit setting `edit_set` on `dataset_id` would store."""
        return edited_definition(self.search.datasets[dataset_id].definition, edit_set)

    @property
    def posted(self) -> list[dict[str, Any]]:
        return self._surface.calls

    @override
    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        edit_set = body.get("set") or {}
        unit = edit_set.get("unit")
        base = self.search.datasets.get(str(body.get("base")))
        if base is None:
            return None
        if isinstance(unit, Mapping) and self.refusal is not None:
            definition = edited_definition(base.definition, edit_set)
            if self.refuses is None or self.refuses(definition):
                retryable = self.refusal.get("retryable") is True or (
                    self.refusal.get("retry_mode") == "retry_after_delay"
                )
                return problem(
                    503 if retryable else 422,
                    str(self.refusal["code"]),
                    "retry" if retryable else "fix",
                    str(self.refusal.get("message") or "Search does not serve this unit here."),
                )
        if not {"base", "set"} <= set(body) <= {"base", "set", "clear"}:
            return super().__call__(body)
        if not edit_set or not set(edit_set) <= {"window", "unit", "facets", "roles"}:
            return None
        definition = _set_on(base.definition, edit_set, body.get("clear") or ())
        names = {name["kind"]: name["node"] for name in base.part["names"]}
        unit_ref = _unit_ref(unit) if isinstance(unit, Mapping) else names["unit"]
        coverage = base.part["coverage"]
        years = (coverage["from"], coverage["to"])
        window = edit_set.get("window")
        if isinstance(window, Mapping) and window.get("kind") == "range":
            years = (max(years[0], window["from"]), min(years[1], window.get("to") or years[1]))
        dataset = minted_id(definition)
        self.stored.append(dataset)
        stored = oda_dataset(
            dataset,
            definition,
            sentence=str(base.part["sentence"]),
            unit_ref=unit_ref,
            provider=names["provider"],
            years=years,
            made_by=(dict(body),),
        )
        # The stored dataset names the source its base names.
        sources = [name for name in base.part["names"] if name["kind"] == "source"]
        return replace(stored, part={**stored.part, "names": [*stored.part["names"], *sources]})

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        if self.raises is not None:
            raise self.raises
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


def search_answer(search: _UnitSearch, *datasets: str) -> dict[str, Any]:
    """Route 4's answer to a question `search`'s held `datasets` each answer a part of,
    in order."""
    parts = [{**search.search.datasets[one].part, "index": i} for i, one in enumerate(datasets)]
    return {"status": "definite", "release": "b" * 64, "parts": parts}


def _answering(answer: Mapping[str, Any]):
    """A `harness.tools.search.Resolver` answering every search with `answer`, a `/v2`
    answer, read with the definitions and currencies dfo-apis stores for its datasets
    (`recorded_answer_digest`), as one to a question in words of as many parts."""

    async def resolve(**kwargs: Any) -> dict[str, Any]:
        resolve.calls.append(kwargs)
        asked = kwargs["parts"] if len(kwargs["parts"]) == len(answer["parts"]) else None
        return await recorded_answer_digest(
            answer, skill_descriptions={}, request_parts=asked or [{} for _ in answer["parts"]]
        )

    resolve.calls = []
    return resolve


async def _searched_parts(
    search: _UnitSearch,
    *datasets: str,
    executor: FakeExecutor | None = None,
    unit: str | None = None,
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools, calling `get_data` on `executor` and reading definitions through
    `search`, after one search answered by a part for each of `datasets`, held
    datasets of `search`, the words asking for `unit` where it names one."""
    executor = executor or FakeExecutor()
    tools = build_orchestrator_tools(
        resolver=_answering(search_answer(search, *datasets)),
        executor=executor,
        definition_surface=search,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    await by_name["search"](
        ctx, [{"variable": "US total ODA", **({"unit": unit} if unit is not None else {})}]
    )
    return by_name, ctx, executor


def _unit_requests(search: _UnitSearch) -> list[dict[str, Any]]:
    """The route 5 edits `search` was posted that set a unit: a part read in another
    unit."""
    return [body for body in search.search.edited() if (body.get("set") or {}).get("unit")]


def _next_turn(conversation: ConversationState, state: Any, turn: int) -> OrchestratorCall:
    """Close the turn whose state is `state` on `conversation` as the Studio
    keeps it (`keep_turn_records`), and open turn `turn` as the Studio opens
    one: seeded with the prior ledger (`ConversationState.prior_ledger_state`),
    with the conversation's earlier blocks and recorded definitions in reach."""
    keep_turn_records(conversation, state)
    conversation.close_turn(final_text="Here it is.")
    conversation.begin_turn()
    current_earlier_blocks.set(conversation.earlier_blocks)
    current_recorded_identity.set(conversation.recorded_identity)
    return OrchestratorCall(
        state={
            "surface": "studio",
            ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state(),
        },
        turn_id=f"turn-{turn}",
    )


# dev Search's version 1 block for US total ODA, 2010 to 2023, in current US dollars
# (`fixtures/turn/share_wholes_through_search.json`): a reading stored before Studio
# read `/v2` answers, which the price key rewrite tests read.
_US_TOTAL_V1 = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "turn" / "share_wholes_through_search.json"
    ).read_text()
)["us_total"]["part"]


def _sibling_part() -> dict[str, Any]:
    """`_US_TOTAL_V1` served in constant prices only as another reading Search
    offered beside it, whose unit id names constant 2022 US dollars: a stored version 1
    reading."""
    block = copy.deepcopy(_US_TOTAL_V1)
    block["resolved"].pop("unit_conversion")
    block["resolved"]["price_bases"] = [
        {"prices": "current", "via": "served"},
        {"prices": "constant", "via": "alternative"},
    ]
    identity = {
        **block["definition"]["identity"],
        "facets": {"unit": {"state": "value", "ref": "ConstantUSD_2022"}},
    }
    sibling = spec_id_for(canonicalize(identity))
    block["resolved"]["alternative_measures"] = [
        {
            "axis": "unit",
            "label": "constant prices",
            "definition": {"spec_id": sibling, "identity": identity},
        }
    ]
    return block


# The members of a route 5 `set` a `get_data` scope stands for.
_SCOPE_MEMBERS = frozenset({"roles", "facets", "window"})


def as_asked(search: _UnitSearch, dataset_id: str) -> str:
    """`dataset_id`, a dataset `get_data` read, named as the dataset it copies where
    route 5 stored it as that dataset's copy under a scope, an edit setting only roles,
    facets or a window (`StubDataset.made_by`), as a fetch over a scope reads
    (`harness.pipeline.window_copy.read_as_stored`); else `dataset_id` itself."""
    held = search.search.datasets.get(dataset_id)
    for body in held.made_by if held is not None else ():
        if (body.get("set") or body.get("clear")) and set(body.get("set") or {}) <= _SCOPE_MEMBERS:
            return str(body["base"])
    return dataset_id


def window_edits(search: _UnitSearch) -> list[dict[str, Any]]:
    """The route 5 edits `search` was posted that set a window: a dataset copied over
    other years."""
    return [body for body in search.search.edited() if "window" in (body.get("set") or {})]


def other_edits(search: _UnitSearch) -> list[dict[str, Any]]:
    """The route 5 edits `search` was posted that set no window."""
    return [body for body in search.search.edited() if "window" not in (body.get("set") or {})]


def stored_copies(search: _UnitSearch) -> list[str]:
    """The id route 5 stored for each edit `search` was posted that set no window
    (`StubDataset.made_by`), in order: `_UnitSearch.stored` without the copies over a
    window."""
    return [dataset for dataset in search.stored if as_asked(search, dataset) == dataset]


# The contract's facet key of each axis a version 1 scope bound a facet by.
_FACET_KEYS = {"measurementMethod": "measurement_method"}


def fetch_edit(scope: Mapping[str, Any]) -> dict[str, Any]:
    """The `fetch` edit that reads what a version 1 `scope` over a dataset named.

    Places are named by node. The window becomes a `/v2` window of any kind, carrying
    the scope's `include` when it has one. Facets are named by node under the
    contract's keys."""
    edit_set: dict[str, Any] = {}
    if (window := scope.get("window")) is not None:
        edit_set["window"] = dataset_window(window)
        if include := window.get("include"):
            edit_set["window"]["include"] = list(include)
    if (facets := scope.get("facets")) is not None:
        edit_set["facets"] = {
            _FACET_KEYS.get(axis, axis): binding.get("ref")
            if isinstance(binding, Mapping)
            else binding
            for axis, binding in facets.items()
        }
    if (entities := scope.get("entities")) is not None:
        edit_set["roles"] = {
            role: [str(ref).removeprefix("dcid:") for ref in refs]
            for role, refs in entities.items()
        }
    extra = {
        key: value for key, value in scope.items() if key not in ("window", "facets", "entities")
    }
    return {"set": edit_set, **extra} if edit_set or not extra else extra
