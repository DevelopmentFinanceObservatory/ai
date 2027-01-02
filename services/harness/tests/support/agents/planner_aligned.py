from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, cast

from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.pipeline.results import Outcome
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurface
from harness.plan.checks.references import AnswerMode
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import AskAnswer, DatasetRequirement, Entity
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ASKS_STATE_KEY,
    PIN_SOURCES_SLOT,
)
from harness.plan.terms.records import Period, Reduction

from .basis_alignment import us_2023_block
from .decision_drafts import drafts
from .planner_agent import (
    _COMPARE,
    _US_MULTILATERAL,
    _US_TOTAL,
    DecisionFactory,
    _difference,
    _FakeToolContext,
    _reduced,
)
from .planner_tools import call_planner_tool, planner_tools
from .route5_wholes import compiled_answer, held_part


def _stated_gross() -> dict[str, Any]:
    block = json.loads(json.dumps(us_2023_block("dac1_total_gross")))
    (entry,) = block["resolved"]["scope_choices"]["entries"]
    entry["origin"] = {"kind": "text", "text": "gross", "start": 3, "end": 8}
    return block


_GROSS = _stated_gross()


_NET = f"spec_{'7' * 32}"


def _left_on_net() -> dict[str, Any]:
    text = json.dumps(_GROSS)
    for old, new in ((_GROSS["spec_id"], _NET), ('"ref": "Gross"', '"ref": "Net"')):
        assert old in text, old
        text = text.replace(old, new)
    block = json.loads(text)
    scope = block["resolved"]["scope_choices"]
    (basis,) = [c for c in scope["choices"] if c["axis"] == "measure_basis"]
    basis["active"], basis["provenance"] = "measure_basis:net", "default"
    scope["entries"] = [e for e in scope["entries"] if e["axis"] != "measure_basis"]
    return block


class _Compiles:
    """A tool surface that answers a compile of the pin `origin` on `option_ids` with the part
    describing `block`, recording each call's arguments in `calls`. A compile of anything else
    fails its assertions, and any other tool is refused.

    A call posting no options describes one of `copies`, the blocks a plan's copies were read from.
    `translates` makes it list the tools the translator compiles against.
    """

    def __init__(
        self,
        block: Mapping[str, Any],
        *,
        origin: str,
        option_ids: list[str],
        copies: Mapping[str, Mapping[str, Any]] | None = None,
        translates: bool = False,
    ) -> None:
        self._block = block
        self._origin = origin
        self._option_ids = option_ids
        self._copies = copies or {}
        self._translates = translates
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        if not self._translates:
            return []
        return await ParentSurface(
            servers=(data_mcp, analysis_mcp), executor=child_executor
        ).list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op != "resolve_definition":
            return ToolCallResult(is_error=True, structured_content={"code": "refused"})
        self.calls.append(arguments)
        if not arguments.get("scope_options"):
            return self._described(arguments)
        assert arguments["spec_id"] == self._origin
        assert list(arguments["scope_options"])[-1:] == self._option_ids
        return compiled_answer(
            json.loads(json.dumps(self._block)),
            self.definitions,
            options=arguments["scope_options"],
        )

    def _described(self, arguments: Mapping[str, Any]) -> ToolCallResult:
        spec_id = arguments["spec_id"]
        source = self._copies.get(spec_id)
        if source is None or set(arguments) != {"spec_id"}:
            return ToolCallResult(is_error=True, structured_content={"code": "refused"})
        return compiled_answer(
            {**json.loads(json.dumps(source)), "spec_id": spec_id}, self.definitions
        )


def _gross_compiles() -> _Compiles:
    return _Compiles(_GROSS, origin=_NET, option_ids=["measure_basis:gross"])


def _multilateral_compiles(
    copies: Mapping[str, Mapping[str, Any]] | None = None, *, translates: bool = False
) -> _Compiles:
    """`_US_MULTILATERAL` answering a resubmit of `_US_TOTAL`'s part on the multilateral row.
    Spec_ids are canonical over the identity, so the compile has US multilateral ODA's spec_id.
    """
    return _Compiles(
        _US_MULTILATERAL,
        origin=_US_TOTAL["spec_id"],
        option_ids=["flow_scope:multilateral"],
        copies=copies,
        translates=translates,
    )


async def gross_and_net_average_parts(ctx: _FakeToolContext, decision: DecisionFactory) -> Plan:
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {_GROSS["spec_id"]: held_part(_GROSS), _NET: held_part(_left_on_net())},
    )
    question = "How does US gross ODA in 2023 compare with its average?"
    ctx.state[ASKS_STATE_KEY] = [question]
    surface = _gross_compiles()

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States of America", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=pin,
        )

    result = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, surface))["propose_plan"],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=(_COMPARE,))],
        evidence_requirements=[
            dataset("first", _GROSS["spec_id"]),
            dataset("second", _NET),
            _reduced("one", "first", Reduction.SUM),
            _reduced("two", "second", Reduction.MEAN),
            _difference("one", "two"),
        ],
        tool_context=ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result
    assert len(surface.calls) == 1
    plan = load_plan(ctx.state)
    assert plan is not None
    return plan
