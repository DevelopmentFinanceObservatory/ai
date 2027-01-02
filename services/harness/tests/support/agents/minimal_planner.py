"""The planner-entry eval's recorded tasks as Studio turns up to the planner node,
the programs the minimal planner tests script, and the picks they make on a card."""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx2
from evals.planner_entry import recordings
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.display import decision_option_id
from harness.graph.nodes.planning import plan_start, planner_node
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    current_earlier_blocks,
    current_recorded_identity,
    windowed_origins,
)
from harness.settings import Settings
from harness.turn.conversation.state import ConversationState
from harness.turn.node import Next, Pause
from harness.turn.slots.budgets import pending_action
from harness.turn.slots.keys import ORCHESTRATOR_PENDING_KEY, ORCHESTRATOR_SPECS_KEY

from .planner_entry import MALAWI, MALAWI_PROGRAM, MALAWI_SPEC, entry, validate
from .planner_host import node_ctx
from .route5_wholes import Fallback, route5_wholes

# A program that lowers to no plan: a read of a spec no reading holds.
UNKNOWN_READ = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32, "ask": [0]}]}


class _Turn:
    """One Studio turn of a recorded task up to its planner node: the turn's state,
    the scripted model, and the adapter Studio builds over them."""

    def __init__(self, task: Any, recording: dict[str, Any], state: dict[str, Any]) -> None:
        self.task = task
        self.recording = recording
        self.state = state
        self.model: Any = None
        self.adapter: PlannerAdapter | None = None
        self.surface: Any = None
        self.ctx = node_ctx(state=state, message=task.question)

    @classmethod
    async def open(cls, task_id: str) -> _Turn:
        entry.quiet_logs()
        task = next(task for task in recordings.load_every_task() if task.id == task_id)
        recording = recordings.load_recording(task.recording_id)
        resolver = entry.RecordedResolver(recording["searches"], question=task.question)
        state = await entry.orchestrator_state(task, resolver)
        action = pending_action(state)
        state.pop(ORCHESTRATOR_PENDING_KEY, None)
        assert action is not None
        turn = cls(task, recording, state)
        await plan_start.run(turn.ctx, action.model_dump(mode="json"))
        return turn

    async def script(
        self,
        script: Sequence[Sequence[tuple[str, dict[str, Any]]]],
        adapter: type[PlannerAdapter] = PlannerAdapter,
    ) -> None:
        """Script the model, and build `adapter` over the recording's tools."""
        surface = entry.recorded_surface(self.recording, schemas=await validate.tool_schemas())
        translation = surface.translation
        # The recording's translation, which answers route 5's edits (`_conversation`).
        self.surface = translation
        self.model = validate.ScriptedModel(script)
        self.adapter = adapter(
            settings=Settings(),
            agent_settings=AgentSettings(),
            surface=surface.tools,
            translate=build_translate(
                surface=translation,
                resolve_entities=translation.resolve_entities,
                anchor_read=entry.no_anchor_read,
                describe_nodes=translation.describe_nodes,
            ),
            client=self.model.client,
        )

    @contextlib.asynccontextmanager
    async def _conversation(self) -> AsyncIterator[None]:
        """The turn's conversation, with route 5 served from the recording's
        translation (`route5_wholes`)."""
        conversation = ConversationState(conversation_id=self.ctx.key.conversation_id)
        conversation.turn.specs = dict(self.state.get(ORCHESTRATOR_SPECS_KEY) or {})
        identities = current_recorded_identity.set(conversation.recorded_identity)
        blocks = current_earlier_blocks.set(conversation.earlier_blocks)
        try:
            async with route5_wholes(
                self.surface, self.state, fallback=_recorded_exchanges(self.recording)
            ):
                yield
        finally:
            current_earlier_blocks.reset(blocks)
            current_recorded_identity.reset(identities)

    async def run(self, node_input: Any = None) -> Next | Pause:
        assert self.adapter is not None
        async with self._conversation():
            return await planner_node(planner=self.adapter).run(self.ctx, node_input or {})

    async def resume(self, node_input: Any, answer: dict[str, Any]) -> Next | Pause:
        assert self.adapter is not None
        async with self._conversation():
            resume = planner_node(planner=self.adapter).resume
            assert resume is not None
            return await resume(self.ctx, node_input or {}, answer)

    def brief(self, request: int = 0) -> str:
        return self.model.requests[request].contents[0].parts[0].text


def _recorded_exchanges(recording: Mapping[str, Any]) -> Fallback:
    """The dfo-apis exchanges `recording` holds, such as the route 6 read of each dataset
    its searches answered, each answered as recorded; `None` for one it lacks."""
    tools = recording["tools"]
    recorded = entry.RecordedSurface(tools)

    async def answer(request: httpx2.Request) -> httpx2.Response | None:
        path = request.url.path + (f"?{request.url.query.decode()}" if request.url.query else "")
        body = json.loads(request.content) if request.content else None
        if entry.apis_key(request.method, path, body) not in tools:
            return None
        return await recorded.apis_exchange(request)

    return answer


def _text_answer(text: str) -> dict[str, Any]:
    return {"answers": {"q1": {"kind": "text", "text": text}}}


ZAMBIA = "aggregate-total-debt-service-zambia"


# Zambia's debt service over 2015 to 2022, an ask across years, which lowering totals
# with the sum on the card as a default.
ZAMBIA_DEBT = {
    "steps": [
        {
            "id": "debt",
            "op": "read",
            "spec": "spec_f0faba53178f77a27243a3972405be35",
            "from": "2015",
            "to": "2022",
            "ask": [0],
        }
    ]
}


_ASK = {"questions": [{"question": "Which years should the ranking cover?"}]}


FRANCE = "rank-france-oda-by-sector-2024"


# France's ODA by sector ranked, and each sector's share of the total across them.
FRANCE_SHARES = {
    "steps": [
        {
            "id": "oda",
            "op": "read",
            "spec": "spec_cef2d255f2f875a72522d3b5b04081b7",
            "from": "2024",
            "to": "2024",
        },
        {"id": "ranked", "op": "top_n", "of": "oda", "by": "sector", "n": 0, "ask": [0]},
        {"id": "shares", "op": "share_of_total", "of": "oda", "over": "sector", "ask": [1]},
    ]
}


# Each sector's share of France's ODA over a total by sector of the same read.
FRANCE_SECTOR_SHARES = {
    "steps": [
        FRANCE_SHARES["steps"][0],
        {"id": "sectors", "op": "aggregate", "of": "oda", "by": "sector", "how": "sum"},
        {"id": "ranked", "op": "top_n", "of": "sectors", "by": "sector", "n": 0, "ask": [0]},
        {"id": "per_sector", "op": "aggregate", "of": "oda", "by": "sector", "how": "sum"},
        {
            "id": "shares",
            "op": "share_of",
            "of": "sectors",
            "per": "per_sector",
            "how": "share",
            "ask": [1],
        },
    ]
}


async def _drafted_malawi(redraft: dict[str, Any] = MALAWI_PROGRAM) -> tuple[_Turn, Plan]:
    """The Malawi turn with its first draft on the card, the model then sending
    `redraft`."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", redraft)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    return turn, Plan.model_validate_json(turn.state["plan"])


def _pick_input(turn: _Turn, plan: Plan, slot: str, chosen: str) -> dict[str, Any]:
    """The planner node's input for a switch of `slot`'s row on `plan`'s card to `chosen`,
    the pick read off the plan as the planner states it, each windowed copy and
    aligned pin of the turn's state taken back to its origin, as the approval node
    reads it (`harness.graph.nodes.approve`)."""
    switch = {"choice_id": f"decision/{slot}", "option_id": decision_option_id(chosen)}
    pick = decision_pick(
        plan,
        choice_id=switch["choice_id"],
        option_id=switch["option_id"],
        to_origin=windowed_origins(turn.state),
        alignments=ALIGNMENTS_SLOT.read(turn.state),
    )
    assert pick is not None
    return {
        "plan": plan.model_dump(mode="json"),
        "pick": pick.model_dump(mode="json"),
        "switch": switch,
    }


def _priced(plan: Plan, basis: str = "current") -> Plan:
    """`plan` with the user's prices for the Malawi part, current unless `basis` says
    otherwise, as admission writes a pick of prices (`harness.pipeline.prices`)."""
    slot = f"user_prices_{MALAWI_SPEC}"
    prices = Decision(
        slot=slot,
        description="Which prices the part reads in.",
        options=[CURRENT_PRICES, CONSTANT_PRICES],
        chosen=CURRENT_PRICES if basis == "current" else CONSTANT_PRICES,
        resolved_by=ResolvedBy.USER,
        rationale="The user chose them.",
        fixes=DecisionFixes(prices=basis),
    )
    dumped = plan.model_dump(mode="json")
    dumped["decisions"].append(prices.model_dump(mode="json"))
    for requirement in dumped["evidence_requirements"]:
        if requirement["id"] == "oda":
            requirement["decision_ids"].append(slot)
            requirement["unit"] = {
                "currency": "USD",
                "prices": basis,
                **({"base_year": 2023} if basis == "constant" else {}),
            }
    return Plan.model_validate(dumped)
