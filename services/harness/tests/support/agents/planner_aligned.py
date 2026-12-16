"""Aligned-identity scenarios the planner and switch tests share: a gross reading
compared with a net one, and the tool surfaces that compile them."""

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
    PinSource,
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
    """US DAC1 total ODA in 2023 counted gross, as dev Search answered it, its gross
    entry read from the asked words ("gross ODA") in place of the choice it was
    recorded from."""
    block = json.loads(json.dumps(us_2023_block("dac1_total_gross")))
    (entry,) = block["resolved"]["scope_choices"]["entries"]
    entry["origin"] = {"kind": "text", "text": "gross", "start": 3, "end": 8}
    return block


_GROSS = _stated_gross()


_NET = f"spec_{'7' * 32}"


def _left_on_net() -> dict[str, Any]:
    """`_GROSS`'s part counted net by default, under the spec_id `_NET`: the measure
    basis no one stated, as Search answers an ask that names none."""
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
    """A tool surface whose `resolve_definition` answers a compile of the pin `origin`
    on the options `option_ids` (route 5's `{base, options}`) with the route 4 part
    describing `block`, the dataset dev Search answered that post with, and holds its
    stored definition in `definitions` (`compiled_answer`), recording each call's
    arguments in `calls`. With `translates` it lists the tools data-mcp and
    analysis-mcp serve, which the translator compiles against; otherwise it lists
    none.

    A call posting no options describes a dataset as it stands: one of `copies`, the
    blocks of the pins a plan's copies were read from, by the copy's spec_id, is
    described as its block under that spec_id. Search refuses every other call.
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
        """The route 4 part describing the copy `arguments` names, as it stands."""
        spec_id = arguments["spec_id"]
        source = self._copies.get(spec_id)
        if source is None or set(arguments) != {"spec_id"}:
            return ToolCallResult(is_error=True, structured_content={"code": "refused"})
        return compiled_answer(
            {**json.loads(json.dumps(source)), "spec_id": spec_id}, self.definitions
        )


def _gross_compiles() -> _Compiles:
    """`_GROSS` answering a resubmit of its part on gross disbursements."""
    return _Compiles(_GROSS, origin=_NET, option_ids=["measure_basis:gross"])


async def _gross_compared_with_net_average(
    ctx: _FakeToolContext, decision: DecisionFactory
) -> Plan:
    """Propose US total ODA in 2023, its total stated gross, compared with its average
    left on net, both on one DAC1 part. The sides differ by their operation, a sum
    against a mean, so the net input is aligned on gross, which Search compiles to
    the spec_id of the user's gross pin. Returns the plan on record."""
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            _GROSS["spec_id"]: PinSource(block=_GROSS, settled=True),
            _NET: PinSource(block=_left_on_net(), settled=True),
        },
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


def _multilateral_compiles(
    copies: Mapping[str, Mapping[str, Any]] | None = None, *, translates: bool = False
) -> _Compiles:
    """`_US_MULTILATERAL` answering a resubmit of `_US_TOTAL`'s part on the
    multilateral row: spec_ids are canonical over the identity, so the compile is
    US multilateral ODA's own spec_id. `copies` are the windowed copies of pins it
    answers a read of, and `translates` lets the translator compile against the tools
    (`_Compiles`)."""
    return _Compiles(
        _US_MULTILATERAL,
        origin=_US_TOTAL["spec_id"],
        option_ids=["provider:multilateral"],
        copies=copies,
        translates=translates,
    )


async def gross_and_net_average_parts(ctx: _FakeToolContext, decision: DecisionFactory) -> Plan:
    """`_gross_compared_with_net_average` with the gross and the net total shown as
    settled `/v2` parts (`held_part`), as a search holds them: the net average is
    aligned on gross through the ready edit its part lists, which `_gross_compiles`
    answers with the gross dataset. Returns the plan on record."""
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
