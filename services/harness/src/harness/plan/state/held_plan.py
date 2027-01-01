from __future__ import annotations

from collections.abc import Collection, Iterable

from harness.plan.model.plan import DecisionPick, Plan, pick_of, stored_plan
from harness.plan.model.requirements import AlignedInput, DatasetRequirement
from harness.plan.state.plan_slots import (
    DECISION_PICK_SLOT,
    FOUND_SOURCES_SLOT,
    PLAN_SLOT,
    PLAN_STATE_KEY,
    WindowedPin,
    stale_whole_pins,
    windowed_origins,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.workflow import SelectedSource


def stored_source(plan: Plan, requirement_id: str) -> SelectedSource | None:
    if plan.workflow is None:
        return None
    step_id = next(
        (
            binding.step_id
            for binding in plan.workflow.evidence_bindings
            if binding.requirement_id == requirement_id
        ),
        None,
    )
    return None if step_id is None else plan.workflow.source_of(step_id)


def rests_on_stale_whole(plan: Plan, state: SessionState) -> bool:
    """Whether a whole of `plan` rests on a pin an earlier release compiled, or a windowed copy of
    one.
    """
    stale = stale_whole_pins(state)
    if not stale:
        return False
    origins = windowed_origins(state)
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is None:
            continue
        source = stored_source(plan, requirement.id)
        pinned = {requirement.source_spec_id, source.spec_id if source is not None else None}
        if any(origins.get(spec_id, spec_id) in stale for spec_id in pinned if spec_id):
            return True
    return False


def keep_found_sources(
    state: SessionState,
    plan: Plan,
    *,
    alignments: Iterable[AlignedInput],
    windowed_pins: Iterable[WindowedPin],
    offered: Collection[str],
) -> None:
    """Drop each found source's block `plan` cannot pin, as it is recorded.

    `offered` are the sources a referral of `plan` can still offer with no search made for them in
    that translation, so their blocks are kept.
    """
    held = FOUND_SOURCES_SLOT.read(state)
    pinned = {
        *(
            requirement.source_spec_id
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
        ),
        *(alignment.origin for alignment in alignments),
        *(pin.windowed_from for pin in windowed_pins),
        *offered,
    }
    kept = {spec_id: block for spec_id, block in held.items() if spec_id in pinned}
    if len(kept) < len(held):
        FOUND_SOURCES_SLOT.write(state, kept)


def load_plan(state: SessionState) -> Plan | None:
    return stored_plan(PLAN_SLOT.read(state), state_key=PLAN_STATE_KEY)


def save_plan(state: SessionState, plan: Plan) -> None:
    PLAN_SLOT.write(state, plan.model_dump_json())


def decision_pick(state: SessionState) -> DecisionPick | None:
    """The option the user picked on the plan card, which the current entry has to state.

    Raises:
        UnreadablePickError: If the slot has a pick this release cannot read.
    """
    return pick_of(DECISION_PICK_SLOT.read(state))


def save_decision_pick(state: SessionState, pick: DecisionPick | None) -> None:
    DECISION_PICK_SLOT.write(state, None if pick is None else pick.model_dump(mode="json"))
