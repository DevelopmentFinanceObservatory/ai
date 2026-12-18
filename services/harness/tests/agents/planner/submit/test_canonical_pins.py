"""`harness.agents.planner.submit.pins.canonical_pins`: a pin the planner writes
naming an id from before the conversation's conversion to `/v2` datasets.

An aliased pin moves to the `/v2` dataset it became; a pin of a dataset dfo-apis
refused to import is refused `source_not_offered`, as no later search mends it. Both
hold through `propose_plan`, whose `admit` runs the move before any other stage.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from harness.agents.planner.submit.pins import canonical_pins
from harness.pipeline.results import Outcome, ProblemCode
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision
from harness.plan.model.requirements import DatasetRequirement, Entity, EvidenceRequirement
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT, PinSource
from harness.plan.terms.records import Period
from harness.turn.slots.keys import CONVERSATION_IDS_SLOT

from ....support.agents.decision_drafts import drafts
from ....support.agents.planner_agent import _FakeToolContext
from ....support.agents.planner_tools import call_planner_tool, planner_tools

_V1: Final = "spec_" + "1" * 32
_V2: Final = "spec_" + "2" * 32
_GONE: Final = "spec_" + "9" * 32
_IDS: Final = {"aliases": {_V1: _V2}, "history_only": {_GONE: "no_family"}}


def _pinned(spec_id: str | None) -> DatasetRequirement:
    return DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
        source_spec_id=spec_id,
    )


@pytest.mark.parametrize(
    ("pin", "moves"),
    [(_V1, {_V1: _V2}), (_V2, {}), (None, {})],
    ids=["aliased", "v2", "unpinned"],
)
def test_a_pin_moves_to_the_dataset_its_id_became(pin: str | None, moves: dict[str, str]) -> None:
    assert canonical_pins([_pinned(pin)], _IDS) == (moves, None)


def test_a_pin_of_a_history_only_dataset_is_refused() -> None:
    moves, refused = canonical_pins([_pinned(_V1), _pinned(_GONE)], _IDS)

    assert moves == {}
    assert refused is not None
    assert refused["code"] == ProblemCode.SOURCE_NOT_OFFERED.value
    assert refused["detail"] == {
        "requirement_id": "aid",
        "spec_id": _GONE,
        "refused": "dataset_history_only",
    }


# --- through `propose_plan` -----------------------------------------------------------


def _proposed(
    spec_id: str,
    decision: Callable[..., Decision],
    requirements: tuple[EvidenceRequirement, ...],
) -> tuple[_FakeToolContext, dict[str, object]]:
    """`propose_plan` pinning `spec_id`, over a conversation converted with `_IDS` whose
    planner was shown `_V2`."""
    ctx = _FakeToolContext()
    CONVERSATION_IDS_SLOT.write(ctx.state, _IDS)
    PIN_SOURCES_SLOT.write(ctx.state, {_V2: PinSource(settled=True)})
    dataset, derived = requirements
    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="Aid to Kenya?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[dataset.model_copy(update={"source_spec_id": spec_id}), derived],
        tool_context=ctx,
    )
    return ctx, result


def test_propose_plan_admits_an_aliased_pin_on_the_dataset_it_became(
    decision: Callable[..., Decision], requirements: tuple[EvidenceRequirement, ...]
) -> None:
    ctx, result = _proposed(_V1, decision, requirements)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    pinned = plan.requirement(requirements[0].id)
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == _V2
    assert _V1 not in plan.model_dump_json()


def test_propose_plan_refuses_a_history_only_pin_and_records_nothing(
    decision: Callable[..., Decision], requirements: tuple[EvidenceRequirement, ...]
) -> None:
    ctx, result = _proposed(_GONE, decision, requirements)

    assert result["code"] == ProblemCode.SOURCE_NOT_OFFERED.value, result
    assert load_plan(ctx.state) is None
