"""The orchestrator tools' fake executor and search, and the recorded parts
the tools tests and the Studio price and unit tests share."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.refusals.codes import ToolErrorCode
from harness.pipeline.contracts import resolver_digest
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.state.plan_slots import current_earlier_blocks, current_recorded_identity
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.slots.frames import PlanStepRef
from harness.turn.slots.keys import ORCHESTRATOR_PRIOR_LEDGER_KEY
from testkit.harness.data_mcp_definitions import (
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    problem,
)

from .. import drawn_cards
from ..agents.route5_wholes import described, stored_definition

SPEC_LIFE = "spec_" + "b" * 32
REF = {"spec_id": SPEC_LIFE, "content_version": "cv_1"}
VIEW = {"dimensions": [{"name": "observationAbout", "values": ["country/NGA"], "plural": False}]}
# The one series every chart of `FakeExecutor` draws.
NIGERIA = {"country/NGA": {"2000": 47.2, "2010": 50.9, "2024": 54.5}}


def mint_record(
    frame: Mapping[str, Any], *, dataset: Mapping[str, Any] | None = None, **scope: Any
) -> MintRecord:
    """The mint record of the retrieval stored under `frame`, of `dataset` (`frame` by
    default) with `scope`, built unchecked, since test pairs spell no real ids."""
    return MintRecord.model_construct(
        frame=FrameRef.model_construct(**frame),
        dataset=FrameRef.model_construct(**(dataset or frame)),
        options=dict(DEFAULT_MINT_OPTIONS),
        scope=scope,
    )


class FakeExecutor:
    # The executor the test made last, whose frames' mint records `_records_of_the_executor`
    # serves.
    current: FakeExecutor | None = None

    def __init__(self) -> None:
        FakeExecutor.current = self
        self.calls: list[tuple[str, dict[str, Any]]] = []
        # The store pairs whose mint record was read.
        self.retrieved: list[dict[str, Any]] = []
        self.landed: list[dict[str, Any]] = []
        # The plan step each landed card's frame was registered from.
        self.landed_steps: list[PlanStepRef | None] = []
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
            },
            "resolved_payload": self.written["payload"],
        }

    def land_component(
        self, component: dict[str, Any], *, plan_step: PlanStepRef | None = None
    ) -> None:
        self.landed.append(component)
        self.landed_steps.append(plan_step)

    def record_of(self, ref: Mapping[str, Any]) -> MintRecord:
        """The mint record of the dataset frame stored under `ref`: its own retrieval."""
        return mint_record(ref)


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
            {"kind": "measure", "label": label, "node": "amount", "role": "assumed"}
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


# dev Search's block for US total ODA, net disbursements, 2010 to 2023, in
# current US dollars, converting into constant US dollars at a base year from
# 1960 to 2025 that completes to 2024 (`fixtures/turn/share_wholes_through_search.json`).
_US_TOTAL = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "turn" / "share_wholes_through_search.json"
    ).read_text()
)["us_total"]["part"]


_US_TOTAL_ID = _US_TOTAL["spec_id"]


_TREND = {"window": {"kind": "range", "start_year": 2010, "end_year": 2022}}


_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}


def _unit_ref(unit: Mapping[str, Any]) -> str:
    """The unit node a `/v2` part names for `unit`, a route 5 `set.unit`."""
    if unit.get("prices") == "constant":
        return f"Constant{unit['currency']}_{unit['base_year']}"
    return f"Currency{unit['currency']}"


def us_total_part(
    dataset_id: str, *, unit_ref: str = "CurrencyUSD", provider: str = "country/USA"
) -> dict[str, Any]:
    """The route 4 part describing `dataset_id` as `_US_TOTAL`'s series, one StatVar it
    serves, its unit the node `unit_ref` names and its provider `provider`, listing on
    its unit axis the unit it is served in, then current and constant 2024 US dollars
    where it is served in neither (`_unit_rows`)."""
    part = described_part(
        dataset_id, _US_TOTAL["resolved"]["rendered_sentence"], rows=14, years=(2010, 2023)
    )
    part["members"] = {"count": 1, "exact": True, "served": 1}
    # The provider's label is the one `_US_TOTAL`'s recorded entity states, its country code.
    label = provider.removeprefix("country/")
    part["names"] = [
        {"about": "origin:", "kind": "provider", "label": label, "node": provider, "role": "asked"},
        {"about": "unit:", "kind": "unit", "label": unit_ref, "node": unit_ref, "role": "asked"},
    ]
    part["alternatives"] = [*part.get("alternatives", ()), *_unit_rows(dataset_id, unit_ref)]
    return part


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
    ready route 5 edit storing the dataset in it."""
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


def _block_provider(block: Mapping[str, Any]) -> str:
    """The provider `block`, a resolve envelope's spec block, binds on its origin side."""
    identity = (block.get("definition") or {}).get("identity") or {}
    origin = (identity.get("entities") or {}).get("origin") or ["country/USA"]
    return str(origin[0])


def _v2_window(window: Mapping[str, Any]) -> dict[str, Any]:
    """`window`, a resolve identity's `requested_window`, as a `/v2` definition states it."""
    if window.get("kind") == "range":
        stated = {"kind": "range", "from": window.get("start_year")}
        return stated | ({"to": window["end_year"]} if window.get("end_year") is not None else {})
    return {"kind": window.get("kind") or "all"}


# The `/v2` role noun of each resolve identity's entity column.
_V2_ROLES = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def _facts(definition: Mapping[str, Any]) -> dict[str, Any]:
    """`definition`, a held dataset's, as a `/v2` definition states it: its facets as
    `{axis: ref}`, its unit and its window. A resolve block's definition is read from its
    identity, whose facets bind refs by value, whose unit facet's request is the unit,
    whose `requested_window` is the window and whose `entities` are the roles, each
    under its `/v2` noun (`_V2_ROLES`)."""
    identity = definition.get("identity")
    if not isinstance(identity, Mapping):
        return dict(definition)
    stated_facets = identity.get("facets") or {}
    facets = {
        axis: facet["ref"]
        for axis, facet in stated_facets.items()
        if isinstance(facet, Mapping) and facet.get("ref")
    }
    kept = {
        key: value
        for key, value in identity.items()
        if key not in ("facets", "requested_window", "identity_version", "entities")
    }
    stated = {**kept, "identity_version": 2, "facets": facets}
    if entities := identity.get("entities"):
        stated["roles"] = {_V2_ROLES.get(role, role): list(refs) for role, refs in entities.items()}
    if isinstance(request := (stated_facets.get("unit") or {}).get("request"), Mapping):
        stated["unit"] = dict(request)
    if isinstance(window := identity.get("requested_window"), Mapping):
        stated["window"] = _v2_window(window)
    return stated


def _edited(base: Mapping[str, Any], edit_set: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 5 stores for an edit setting `edit_set` on a dataset whose
    definition is `base`: each facet set replaces the base's, and a unit set replaces
    the base's unit facet."""
    stated = _facts(base)
    facets = {**(stated.get("facets") or {}), **(edit_set.get("facets") or {})}
    if "unit" in edit_set:
        facets.pop("unit", None)
    kept = {key: value for key, value in edit_set.items() if key != "facets"}
    return {**stated, **kept, "facets": facets}


def _stored_id(definition: Mapping[str, Any]) -> str:
    """The id the double stores a dataset whose definition is `definition` under: a hash
    of the definition, so two edits storing one definition store one dataset."""
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    return f"spec_{digest[:32]}"


def _block_unit_ref(block: Mapping[str, Any]) -> str:
    """The unit node `block`, a resolve envelope's spec block or definition, binds."""
    identity = block.get("identity") or (block.get("definition") or {}).get("identity") or {}
    unit = (identity.get("facets") or {}).get("unit") or {}
    if isinstance(unit.get("request"), Mapping):
        return _unit_ref(unit["request"])
    facet = ((block.get("resolved") or {}).get("facets") or {}).get("unit") or {}
    return str(unit.get("ref") or facet.get("ref") or "CurrencyUSD")


class _UnitSearch:
    """data-mcp's `resolve_definition` for a part read in another unit, run in process
    (`DataMcpDefinitions`) over dfo-apis' `/v2` routes (`SearchStub`).

    Route 4 describes each block held (`hold`), `_US_TOTAL` and the constant reading
    `_sibling_part` offers among them, as `us_total_part` in the unit the block binds.
    Route 5 stores each edit of a held dataset (`{base, set: {unit?, facets?}}`) as the
    dataset of the definition it makes (`_edited`), under that definition's hash, so two
    edits making one definition store one dataset, described as `_US_TOTAL`'s series in
    the unit it sets, else its base's, or refuses an edit setting a unit with `refusal` (`{"code", "retryable"?}`)
    as a problem; a call raises `raises` before reaching data-mcp.

    `posted` holds each call's arguments, `stored` the id route 5 stored for each edit,
    in order, and `search` the routes' own record (`SearchStub.posted`)."""

    def __init__(
        self, *, refusal: dict[str, Any] | None = None, raises: Exception | None = None
    ) -> None:
        self.refusal = refusal
        # Which unit edits `refusal` refuses, by the definition each would store; all
        # when unset.
        self.refuses: Callable[[Mapping[str, Any]], bool] | None = None
        self.raises = raises
        self.stored: list[str] = []
        self.search = SearchStub(edits=self._edit)
        self._surface = DataMcpDefinitions(search=self.search)
        self.hold(_US_TOTAL)
        self.hold(_sibling_part())

    def hold(self, block: Mapping[str, Any]) -> None:
        """Hold `block`'s dataset, and each other measure it offers, for route 4 to
        describe in the unit each binds."""
        offered = (block.get("resolved") or {}).get("alternative_measures") or ()
        held = [block, *offered]
        for one in held:
            definition = one.get("definition") or {}
            spec_id = one.get("spec_id") or definition.get("spec_id")
            if spec_id and spec_id not in self.search.datasets:
                part = us_total_part(
                    spec_id, unit_ref=_block_unit_ref(one), provider=_block_provider(one)
                )
                self.search.hold(StubDataset(part=part, definition=_facts(definition)))

    def definition(self, dataset_id: str) -> dict[str, Any]:
        """The definition the dataset `dataset_id` states, as `_facts` reads it."""
        return _facts(self.search.datasets[dataset_id].definition)

    def would_store(self, dataset_id: str, edit_set: Mapping[str, Any]) -> dict[str, Any]:
        """The definition an edit setting `edit_set` on `dataset_id` would store."""
        return _edited(self.search.datasets[dataset_id].definition, edit_set)

    @property
    def posted(self) -> list[dict[str, Any]]:
        return self._surface.calls

    def _edit(self, body: Mapping[str, Any]) -> StubDataset | dict[str, Any] | None:
        edit_set = body.get("set") or {}
        unit = edit_set.get("unit")
        base = self.search.datasets[str(body["base"])]
        definition = _edited(base.definition, edit_set)
        if (
            isinstance(unit, Mapping)
            and self.refusal is not None
            and (self.refuses is None or self.refuses(definition))
        ):
            retryable = self.refusal.get("retryable") is True or (
                self.refusal.get("retry_mode") == "retry_after_delay"
            )
            return problem(
                503 if retryable else 422,
                str(self.refusal["code"]),
                "retry" if retryable else "fix",
                str(self.refusal.get("message") or "Search does not serve this unit here."),
            )
        names = {name["kind"]: name["node"] for name in base.part["names"]}
        unit_ref = _unit_ref(unit) if isinstance(unit, Mapping) else names["unit"]
        stored = _stored_id(definition)
        self.stored.append(stored)
        return StubDataset(
            part=us_total_part(stored, unit_ref=unit_ref, provider=names["provider"]),
            definition=definition,
            made_by=(dict(body),),
        )

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        if self.raises is not None:
            raise self.raises
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def _searched_parts(
    definition_surface: _UnitSearch,
    *blocks: dict[str, Any],
    executor: FakeExecutor | None = None,
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools, calling `get_data` on `executor`, after one search
    answered by a part for each of `blocks`."""
    executor = executor or FakeExecutor()
    for block in blocks:
        definition_surface.hold(block)
    envelope = {
        "status": "resolved",
        "parts": [
            {"status": "definite", "variable_text": "US total ODA", "spec": block}
            for block in blocks
        ],
    }
    tools = build_orchestrator_tools(
        resolver=_resolver(resolver_digest(envelope)),
        executor=executor,
        definition_surface=definition_surface,
    )
    by_name = {fn.__name__: fn for fn in tools}
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")
    await by_name["search"](ctx, [{"variable": "US total ODA"}])
    return by_name, ctx, executor


def _unit_requests(search: _UnitSearch) -> list[dict[str, Any]]:
    """The route 5 edits `search` was posted that set a unit: a part read in another
    unit, apart from a definition on record described again."""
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


def _sibling_part() -> dict[str, Any]:
    """`_US_TOTAL` served in constant prices only as another reading Search
    offered beside it, whose unit id names constant 2022 US dollars."""
    block = copy.deepcopy(_US_TOTAL)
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
