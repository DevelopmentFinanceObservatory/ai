from __future__ import annotations

from collections.abc import Collection, Iterable

from harness.plan.model.plan import DecisionPick, Plan, pick_of, stored_plan
from harness.plan.model.requirements import AlignedInput, DatasetRequirement
from harness.plan.state.plan_slots import (
    DECISION_PICK_STATE_KEY,
    FOUND_SOURCES_STATE_KEY,
    PLAN_STATE_KEY,
    WindowedPin,
    found_sources,
    stale_whole_pins,
    windowed_origins,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.workflow import SelectedSource


def _stored_source(plan: Plan, requirement_id: str) -> SelectedSource | None:
    """The source `plan`'s workflow stores for the step retrieving `requirement_id`,
    `None` before compile or where no step retrieves it."""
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
    """Whether a whole of `plan` (`DatasetRequirement.whole_of`) is pinned, or
    retrieved, from a whole pin an earlier release compiled (`stale_whole_pins`),
    or from a copy of one over another window (`windowed_origins`)."""
    stale = stale_whole_pins(state)
    if not stale:
        return False
    origins = windowed_origins(state)
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is None:
            continue
        source = _stored_source(plan, requirement.id)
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

    Kept are the block of each requirement's pin, of the pin each compile in
    `alignments` was compiled from (`AlignedInput.origin`), of the pin each
    copy in `windowed_pins` copies (`WindowedPin.windowed_from`), and of each
    source in `offered`: those a referral of `plan` can still offer from the
    discovery log with no search made for it in that translation
    (`harness.pipeline.translation.discovery.log.DiscoveryLog.offered_for`). Translation of `plan`
    holds the blocks each search it makes offers. Writes nothing when
    nothing drops.
    """
    held = found_sources(state)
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
        state[FOUND_SOURCES_STATE_KEY] = kept


def load_plan(state: SessionState) -> Plan | None:
    """Return the plan held in session `state`, or `None` when none is (`stored_plan`)."""
    return stored_plan(state.get(PLAN_STATE_KEY), state_key=PLAN_STATE_KEY)


def save_plan(state: SessionState, plan: Plan) -> None:
    """Record `plan` as the one session `state` holds."""
    state[PLAN_STATE_KEY] = plan.model_dump_json()


def decision_pick(state: SessionState) -> DecisionPick | None:
    """The pick on the plan card that the planner's current entry holds
    (`DECISION_PICK_STATE_KEY`), or `None`.

    Raises:
        UnreadablePickError: If the slot holds a pick this release cannot read.
    """
    return pick_of(state.get(DECISION_PICK_STATE_KEY))


def save_decision_pick(state: SessionState, pick: DecisionPick | None) -> None:
    """Record the pick the planner's current entry holds, or clear it with `None`."""
    state[DECISION_PICK_STATE_KEY] = None if pick is None else pick.model_dump(mode="json")
