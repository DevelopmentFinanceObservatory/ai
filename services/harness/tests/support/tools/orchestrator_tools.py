"""The orchestrator tools' fake executor and search, and the recorded parts
the tools tests and the Studio price and unit tests share."""

from __future__ import annotations

import copy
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

from .. import drawn_cards
from ..search_results import search_result_parts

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


class _UnitSearch:
    """data-mcp's `resolve_definition` for a part read in another unit: each
    identity posted is answered with `_US_TOTAL` under the posted spec_id and
    identity, served in the unit ref the identity binds where it binds one,
    or refused with `refusal`, or not called, raising `raises`."""

    def __init__(
        self, *, refusal: dict[str, Any] | None = None, raises: Exception | None = None
    ) -> None:
        self.refusal = refusal
        self.raises = raises
        self.posted: list[dict[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        del op, on_progress
        if self.raises is not None:
            raise self.raises
        self.posted.append(dict(arguments))
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=self.refusal, text="refused")
        spec = copy.deepcopy(_US_TOTAL)
        spec["spec_id"] = arguments["spec_id"]
        spec["definition"] = {
            **spec["definition"],
            "spec_id": arguments["spec_id"],
            "identity": arguments["identity"],
        }
        ref = ((arguments["identity"].get("facets") or {}).get("unit") or {}).get("ref")
        if ref is not None:
            spec["resolved"]["facets"]["unit"]["ref"] = ref
        part = {"status": "definite", "variable_text": "US total ODA", "spec": spec}
        return ToolCallResult(
            is_error=False, **search_result_parts({"status": "resolved", "parts": [part]})
        )


async def _searched_parts(
    definition_surface: _UnitSearch,
    *blocks: dict[str, Any],
    executor: FakeExecutor | None = None,
) -> tuple[dict[str, Any], OrchestratorCall, FakeExecutor]:
    """The tools, calling `get_data` on `executor`, after one search
    answered by a part for each of `blocks`."""
    executor = executor or FakeExecutor()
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
    """The identities `search` was posted that request a unit: a part read in
    another unit, apart from a definition on record read again."""
    return [
        posted
        for posted in search.posted
        if ((posted["identity"].get("facets") or {}).get("unit") or {}).get("request")
    ]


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
