"""Aligned-identity scenarios the planner and switch tests share: a gross reading
compared with a net one, and the tool surfaces that compile them."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, cast

from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from data_mcp.server import mcp as data_mcp
from harness.pipeline.results import Outcome
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurface
from harness.pipeline.surface.vouched import vouched_executor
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
    """A tool surface whose `resolve_definition` answers `block` to a resubmit of the
    part `base` names on the options `option_ids`, as dev Search answered that post,
    recording each call's arguments in `calls`. With `translates` it lists the tools
    data-mcp and analysis-mcp serve, which the translator compiles against; otherwise
    it lists none.

    A call with no `scope_entries` is a plan's windowed copy of a pin read back: it
    posts the copy's identity under the spec_id it hashes to, and dev Search answers
    with the block of the pin it copies (`copies`, by copy spec_id) under that identity.
    Search refuses every other call.
    """

    def __init__(
        self,
        block: Mapping[str, Any],
        *,
        base: Mapping[str, Any],
        option_ids: list[str],
        copies: Mapping[str, Mapping[str, Any]] | None = None,
        translates: bool = False,
    ) -> None:
        self._block = block
        self._base = base
        self._option_ids = option_ids
        self._copies = copies or {}
        self._translates = translates
        self.calls: list[Mapping[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        if not self._translates:
            return []
        return await ParentSurface(
            servers=(data_mcp, analysis_mcp), executor=vouched_executor
        ).list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op != "resolve_definition":
            return ToolCallResult(is_error=True, structured_content={"code": "refused"})
        self.calls.append(arguments)
        if not arguments.get("scope_entries"):
            return self._copy(arguments)
        assert arguments["spec_id"] == self._base["spec_id"]
        assert arguments["identity"] == self._base["identity"]
        assert [e["option_id"] for e in arguments["scope_entries"]][-1:] == self._option_ids
        part = {"status": "definite", "spec": json.loads(json.dumps(self._block))}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: {"parts": [part]}})

    def _copy(self, arguments: Mapping[str, Any]) -> ToolCallResult:
        """The part of the pin `arguments` posts a copy of, with the posted identity."""
        spec_id, identity = arguments["spec_id"], arguments["identity"]
        hashed = spec_id_for(canonicalize(identity))
        source = self._copies.get(spec_id)
        if hashed != spec_id or source is None:
            return ToolCallResult(is_error=True, structured_content={"code": "refused"})
        spec = json.loads(json.dumps(source))
        spec["spec_id"] = spec_id
        spec["definition"]["identity"] = identity
        part = {"status": "definite", "spec": spec}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: {"parts": [part]}})


def _gross_compiles() -> _Compiles:
    """`_GROSS` answering a resubmit of its part on gross disbursements."""
    scope = _GROSS["resolved"]["scope_choices"]
    return _Compiles(_GROSS, base=scope["base"], option_ids=["measure_basis:gross"])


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
    scope = _US_TOTAL["resolved"]["scope_choices"]
    return _Compiles(
        _US_MULTILATERAL,
        base=scope["base"],
        option_ids=["provider:multilateral"],
        copies=copies,
        translates=translates,
    )
