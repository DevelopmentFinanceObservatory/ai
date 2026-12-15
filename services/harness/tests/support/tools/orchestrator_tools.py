"""The orchestrator tools' fake executor and search, and the recorded parts
the tools tests and the Studio price and unit tests share."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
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


def us_total_part(dataset_id: str, *, unit_ref: str = "CurrencyUSD") -> dict[str, Any]:
    """The route 4 part describing `dataset_id` as `_US_TOTAL`'s series, its unit the node
    `unit_ref` names."""
    part = described_part(
        dataset_id, _US_TOTAL["resolved"]["rendered_sentence"], rows=14, years=(2010, 2023)
    )
    part["names"] = [
        {"kind": "provider", "label": "United States", "node": "country/USA", "role": "asked"},
        {"kind": "unit", "label": unit_ref, "node": unit_ref, "role": "asked"},
    ]
    return part


def _stored_id(edit: Mapping[str, Any]) -> str:
    """The id the double stores `edit`'s dataset under: a hash of the body."""
    digest = hashlib.sha256(json.dumps(edit, sort_keys=True).encode()).hexdigest()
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
    Route 5 stores each edit of a held dataset (`{base, set: {unit?, facets?}}`) as a
    dataset of its own, described as `_US_TOTAL`'s series in the unit it sets, else its
    base's, or refuses an edit setting a unit with `refusal` (`{"code", "retryable"?}`)
    as a problem; a call raises `raises` before reaching data-mcp.

    `posted` holds each call's arguments, `stored` the id route 5 stored for each edit,
    in order, and `search` the routes' own record (`SearchStub.posted`)."""

    def __init__(
        self, *, refusal: dict[str, Any] | None = None, raises: Exception | None = None
    ) -> None:
        self.refusal = refusal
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
                self.search.hold(
                    StubDataset(
                        part=us_total_part(spec_id, unit_ref=_block_unit_ref(one)),
                        definition=definition,
                    )
                )

    @property
    def posted(self) -> list[dict[str, Any]]:
        return self._surface.calls

    def _edit(self, body: Mapping[str, Any]) -> StubDataset | dict[str, Any] | None:
        edit_set = body.get("set") or {}
        unit = edit_set.get("unit")
        if isinstance(unit, Mapping) and self.refusal is not None:
            retryable = self.refusal.get("retryable") is True or (
                self.refusal.get("retry_mode") == "retry_after_delay"
            )
            return problem(
                503 if retryable else 422,
                str(self.refusal["code"]),
                "retry" if retryable else "fix",
                str(self.refusal.get("message") or "Search does not serve this unit here."),
            )
        base = self.search.datasets[str(body["base"])]
        unit_ref = (
            _unit_ref(unit)
            if isinstance(unit, Mapping)
            else next(n["node"] for n in base.part["names"] if n["kind"] == "unit")
        )
        stored = _stored_id(body)
        self.stored.append(stored)
        return StubDataset(
            part=us_total_part(stored, unit_ref=unit_ref),
            definition=dict(edit_set),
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
