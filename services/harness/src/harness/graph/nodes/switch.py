"""The `switch` node: a scope, count or unit choice on the plan card moved to another option, in
code, or with no plan for a chip under an answer.

A scope switch posts the ready edit its source's `/v2` part lists, so the harness builds no
identity, entry or group. A re-pinned requirement drops the source it stated, or discovery, compile
and the evidence check would judge the new dataset against the old one's name.

A switch that fails or is stopped offers the unchanged plan with `switch_failed`, and puts back the
plan, the planner's drafting state and the turn's readings.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypedDict, cast

from common.mcp.echoed_text import quoted_value
from common.mcp.refusal import RetryMode
from pydantic import ValidationError

from harness.agents.host.decision_pick import picks_the_chosen_option
from harness.agents.host.events import GraphEvent
from harness.agents.host.switch_outcome import restorable_state, restore, statement_of
from harness.agents.planner.draft.program import repinned_program
from harness.agents.planner.reads.source_reads import run_together
from harness.cards.plan_card.display import (
    DECISION_CHOICE_PREFIX,
    chosen_count_decision,
    chosen_scope_decision,
    count_options,
    decision_option_id,
    listed_together,
    pinned_choice_id,
    switchable_decision,
)
from harness.cards.plan_card.display import choice_id as row_choice_id
from harness.cards.plan_card.sentence_tables import StopCode
from harness.cards.records.chips import (
    CHIP_STALE_NOTE,
    is_count_choice,
    stored_choice,
    stored_count,
)
from harness.cards.records.text import SearchReading
from harness.cards.units.offer import (
    offered_unit_refusal,
    row_units,
    served_unit,
    unit_option_id,
    unit_phrase,
)
from harness.cards.units.switch import UnitRefused, UnitResubmitted
from harness.graph.interfaces import PlannerModel
from harness.graph.nodes.orchestrate import reread_in_unit, turn_id
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.prices import (
    PRICES_SLOT_PREFIX,
    UNIT_SLOT_PREFIX,
    absorbed_rows,
    unabsorbed_parts,
)
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import (
    DefinitionNotResolvedError,
)
from harness.pipeline.translation.discovery.resolution import resolve_definition, resolving_once
from harness.pipeline.translation.discovery.search import requirement_parties
from harness.plan.card import plan_card
from harness.plan.model.decisions import Decision, is_scope_choice
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import exact_codes, repinned
from harness.plan.model.requirements import AlignedInput, DatasetRequirement
from harness.plan.search.alternatives import (
    answered_part,
    mark_settled_axes,
    moved_alternatives,
    part_alternatives,
    settled_after_edit,
)
from harness.plan.search.answer import (
    ANSWER_ENTRY_KEY,
    answer_exact_codes,
    block_source,
    dataset_id,
    entry_block,
)
from harness.plan.search.dataset_definition import PartRecords
from harness.plan.search.dataset_edit import (
    APIS_UNAVAILABLE,
    UPSTREAM_UNAVAILABLE,
    EditNotAppliedError,
    described_answer,
    edited_answer,
    ready_edit,
)
from harness.plan.search.envelope import paired_sets, readable_source, with_switched_names
from harness.plan.search.scope_choices import (
    mark_planner_axes,
    planner_axes,
)
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    PIN_SOURCES_SLOT,
    WINDOWED_PINS_SLOT,
    PinSource,
    compiled_pin,
    earlier_blocks,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.tools.call import OrchestratorCall
from harness.turn.node import Next, Node, NodeCtx
from harness.turn.slots.keys import (
    ORCHESTRATOR_APPLIED_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.searches import conversation_readings, readable_plan, store_search
from harness.turn.slots.units import (
    counted_from,
    held_part_records,
    hold_currencies,
    own_block,
    pin_block,
    record_units_reread,
    stated_unit,
    unit_row_offers,
    unit_rows,
    units_served,
    user_prices,
)
from harness.wire.units import UnitChoice, UnitOffer

logger = logging.getLogger(__name__)

# The codes Search refuses a switch it cannot apply with (422).
_OPTION_UNAVAILABLE = "requested_option_unavailable"
_SCOPE_REFUSALS = frozenset({_OPTION_UNAVAILABLE, "conflicting_requested_options"})

# The revision refusals a later switch to the same option can escape: no time left, or a service
# that did not answer. Every other refusal of a revision, which calls no model, repeats.
RETRYABLE_REVISION_CODES = frozenset(
    {
        StopCode.TURN_WALL_TIME_SPENT.value,
        StopCode.DISCOVERY_UNAVAILABLE.value,
        ProblemCode.SURFACE_UNAVAILABLE.value,
        ProblemCode.STATED_SCOPE_UNAVAILABLE.value,
    }
)

APPLY_CHOICE_STEP_TOOL = "apply_choice"
SCOPE_CHOICE_NOT_APPLIED = "scope_choice_not_applied"
SWITCH_CANCELLED = "switch_cancelled"


class _Pick(TypedDict):
    """The option a chip picks: the choice and the option, as its step records them."""

    choice_id: str
    option_id: str


class SwitchFailedError(Exception):
    """A switch or chip that cannot be applied. `reason` is the sentence the card shows, and
    `retryable` whether the same switch can succeed later. `answer` is a chip's fetch that raised
    inside DFO, handed to the agent as its fetch would be.
    """

    def __init__(
        self,
        reason: str,
        *,
        code: str,
        retryable: bool = False,
        answer: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code
        self.retryable = retryable
        self.answer = answer


def switch_node(*, planner: PlannerModel, definition_surface: ToolSurface) -> Node[GraphEvent]:
    async def switch(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """Apply the switch and offer the plan again: revised, with what else moved, or unchanged
        with `switch_failed`, which the card shows on the row, so no chat message repeats it.
        """
        pick = node_input.get("switch") if isinstance(node_input, dict) else None
        pick = pick if isinstance(pick, dict) else {}
        plan = readable_plan(ctx, ctx.state.get("plan"))
        assert plan is not None, "approve routes a switch only for a plan it read"
        choice_id, option_id = str(pick.get("choice_id")), str(pick.get("option_id"))
        # What a switch that fails or is stopped puts back.
        before = restorable_state(ctx)
        try:
            # A `resolve_definition` call this turn already made is served its answer.
            with resolving_once(cast(SessionState, ctx.state)):
                output = await unless_stopped(
                    ctx,
                    _switched_plan(
                        ctx,
                        plan,
                        choice_id=choice_id,
                        option_id=option_id,
                        unit=pick.get("unit"),
                        planner=planner,
                        surface=definition_surface,
                    ),
                )
        except SwitchFailedError as exc:
            restore(ctx, before)
            output = switch_failed_offer(plan, choice_id=choice_id, option_id=option_id, error=exc)
        return Next("offer", output)

    # A stopped switch offers the unchanged plan, whose pause records the Stop.
    return Node(run=switch, stop_edges=frozenset({"offer"}))


def switch_failed_offer(
    plan: PlannerPlan, *, choice_id: str, option_id: str, error: SwitchFailedError
) -> dict[str, Any]:
    """The `approve` payload offering `plan` unchanged after a failed switch."""
    logger.info(
        "plan switch not applied: choice_id=%s option_id=%s code=%s",
        choice_id,
        option_id,
        error.code,
    )
    return plan_card(
        plan,
        summary=error.reason,
        switch_failed={
            "choice_id": choice_id,
            "option_id": option_id,
            "code": error.code,
            "reason": error.reason,
            "retryable": error.retryable,
        },
    )


async def unless_stopped(
    ctx: NodeCtx[GraphEvent], revision: Awaitable[dict[str, Any]]
) -> dict[str, Any]:
    """`revision`'s payload, unless the user stops the switch first, which raises
    `SwitchFailedError` under `SWITCH_CANCELLED`.

    The first Stop ends the revision, not the turn. The scope closes before any cleanup, so a later
    Stop ends the turn. A revision that ends in any way once the Stop came, even with an error, ends
    stopped, except a pick's replan that ended on a question for the user, which is the user's to
    answer.
    """
    running = asyncio.ensure_future(revision)
    stopped: asyncio.Future[Any] | None = None
    finished: set[asyncio.Future[Any]] = set()
    was_stopped = False
    try:
        # The scope closes as the wait returns, before any cleanup awaits, so a Stop either lands
        # while the revision can still be stopped or finds the scope closed and ends the turn.
        async with ctx.stop.open() as stop:
            stopped = asyncio.ensure_future(stop.wait())
            racing: set[asyncio.Future[Any]] = {running, stopped}
            try:
                finished, _ = await asyncio.wait(racing, return_when=asyncio.FIRST_COMPLETED)
            finally:
                was_stopped = stop.is_set()
    finally:
        unfinished = {
            waiting for waiting in (running, stopped) if waiting is not None and not waiting.done()
        }
        for waiting in unfinished:
            waiting.cancel()
        if unfinished:
            # Raises nothing the tasks raise. A cancellation of the node raises.
            await asyncio.wait(unfinished)
    if running in finished and not running.cancelled() and (not was_stopped or _asked(running)):
        return running.result()
    error = None if running.cancelled() else running.exception()
    if error is not None:
        logger.info("stopped plan switch raised: %r", error)
    raise SwitchFailedError(
        "You stopped this change, so the plan is as it was.",
        code=SWITCH_CANCELLED,
        retryable=True,
    )


def _asked(running: asyncio.Future[Any]) -> bool:
    if running.exception() is not None:
        return False
    result = running.result()
    return isinstance(result, dict) and "asked" in result


async def _switched_plan(
    ctx: NodeCtx[GraphEvent],
    plan: PlannerPlan,
    *,
    choice_id: str,
    option_id: str,
    unit: object = None,
    planner: PlannerModel,
    surface: ToolSurface,
) -> dict[str, Any]:
    """The `approve` payload of `plan` revised for the switch. Raises `SwitchFailedError` with the
    note to show.
    """
    if picks_the_chosen_option(plan, choice_id=choice_id, option_id=option_id):
        raise _already_chosen()
    slot = choice_id.removeprefix(DECISION_CHOICE_PREFIX)
    if choice_id.startswith(DECISION_CHOICE_PREFIX) and slot.startswith(UNIT_SLOT_PREFIX):
        return await _switched_unit(
            ctx,
            plan,
            slot,
            option_id=option_id,
            unit=unit,
            planner=planner,
            surface=surface,
        )
    priced = next((d for d in plan.decisions if d.slot == slot), None)
    if (
        choice_id.startswith(DECISION_CHOICE_PREFIX)
        and slot.startswith(PRICES_SLOT_PREFIX)
        and priced is not None
        and not switchable_decision(priced)
    ):
        # A part's prices row stating a whole unit offers no switch. A switchable prices row replans
        # with the pick.
        raise _unit_not_switchable()
    counted = chosen_count_decision(plan, choice_id)
    if counted is not None:
        return await _switched_count(
            ctx, plan, counted, choice_id=choice_id, option_id=option_id, planner=planner
        )
    clicked = chosen_scope_decision(plan, choice_id)
    if clicked is None or clicked.scope is None:
        raise _choice_gone()
    axis = clicked.scope.axis
    state = cast(SessionState, ctx.state)
    to_origin = {
        copy.spec_id: copy.windowed_from for copy in WINDOWED_PINS_SLOT.read(state).values()
    }
    held = ALIGNMENTS_SLOT.read(state)
    readings = _readings(ctx)
    on_record = held_sources(state)
    stated = statement_of(plan, state)
    together = listed_together(plan, clicked.slot)
    targets = [
        _edit_target(
            plan,
            decision,
            state=state,
            on_record=on_record,
            stated=stated,
            held=held,
            to_origin=to_origin,
            readings=readings,
        )
        for decision in together
    ]
    return await _switched_by_edit(
        ctx,
        plan,
        targets,
        axis=axis,
        choice_id=choice_id,
        option_id=option_id,
        label=_option_label(clicked, option_id),
        planner=planner,
        surface=surface,
    )


def _option_label(decision: Decision, option_id: str) -> str:
    assert decision.scope is not None
    return next(
        (
            label
            for label, state in zip(decision.options, decision.scope.options, strict=False)
            if state.option_id == option_id
        ),
        option_id,
    )


@dataclass(frozen=True)
class _EditTarget:
    """What one decision of the switched row moves.

    `moved_for` is `None` for a pin's scope decision, which every requirement stating `pin` follows.
    For an input alignment moved onto a compile, the decision is that requirement's alone:
    `moved_for` is its id, and `dataset` and `block` are the compile's.
    """

    pin: str
    reading: SearchReading
    dataset: str
    part: Mapping[str, Any] | None = None
    block: Mapping[str, Any] | None = None
    moved_for: str | None = None


def _edit_target(
    plan: PlannerPlan,
    decision: Decision,
    *,
    state: SessionState,
    on_record: Mapping[str, PinSource],
    stated: PlannerPlan,
    held: Mapping[str, AlignedInput],
    to_origin: Mapping[str, str],
    readings: Sequence[SearchReading],
) -> _EditTarget:
    """What switching `decision` moves. A windowed copy is read as the pin it copies.

    A decision on an axis alignment moved for one requirement moves that requirement alone, from the
    compile it is pinned to, and the input keeps the words and roles of the pin it states.

    Raises `SwitchFailedError` when nothing on record has what the switch reads, or the requirements
    stating the pin read it in different words or parties.
    """
    if decision.fixes is None or decision.scope is None:
        raise _choice_gone()
    pinned = decision.fixes.source_spec_id or ""
    pin = to_origin.get(pinned, pinned)
    if is_scope_choice(decision):
        source = on_record.get(pin)
        block = source.spec_block(pin) if source is not None else None
        part = (source.answer if source is not None else None) or answered_part(block)
        reading = next((r for r in readings if r.spec_id == pin), None)
        return _EditTarget(
            pin=pin,
            reading=reading or _stated_reading(stated, pin=pin),
            dataset=pin,
            part=part,
            block=block if part is not None or reading is None else None,
        )
    if decision.caveat is not None:
        raise _choice_gone()
    moved = next(
        (
            entry
            for requirement in plan.evidence_requirements
            if decision.slot in requirement.decision_ids
            and (entry := held.get(requirement.id)) is not None
        ),
        None,
    )
    if moved is None:
        raise _choice_gone()
    compiled = compiled_pin(state, moved)
    if compiled is None:
        raise _record_gone()
    reading = next((r for r in readings if r.spec_id == moved.stated_pin), None)
    if moved.stated_pin is None or reading is None:
        raise _record_gone()
    return _EditTarget(
        pin=moved.stated_pin,
        reading=reading,
        dataset=compiled.spec_id,
        part=answered_part(compiled.block),
        block=compiled.block,
        moved_for=moved.requirement_id,
    )


async def _described(target: _EditTarget, surface: ToolSurface, *, label: str) -> _EditTarget:
    """`target` with its `/v2` part, described by dfo-apis when it has none. Raises
    `SwitchFailedError` when the answer is not one definite part.
    """
    if target.part is not None:
        return target
    try:
        part = await resolve_definition(surface, spec_id=target.dataset)
    except DefinitionNotResolvedError as exc:
        logger.info(
            "plan switch source not described: pin=%s code=%s: %s", target.pin, exc.code, exc
        )
        failure = "unanswered" if exc.retryable or exc.not_issued else "empty"
        raise _compile_failed(
            failure, label=label, code=exc.code or SCOPE_CHOICE_NOT_APPLIED
        ) from exc
    if part.get("status") != "definite" or dataset_id(part) is None:
        raise _compile_failed("empty", label=label, code=SCOPE_CHOICE_NOT_APPLIED)
    return replace(target, part=part)


@dataclass(frozen=True)
class _Edited:
    """One source an edit moved. `renamed` has the new label of each set the edit gave one, by the
    label it had.
    """

    target: _EditTarget
    answer: Mapping[str, Any]
    spec_id: str
    digest: dict[str, Any]
    renamed: Mapping[str, str] = field(default_factory=dict)


async def _edited(
    target: _EditTarget, *, state: SessionState, axis: str, option_id: str, label: str
) -> _Edited:
    """`target` moved to `option_id` on `axis` by the ready edit of its part's alternative.

    The digest keeps the words of the reading it replaces, and its block the names the switched
    source's parties had, so a requirement naming "Africa" names what the option counts as Africa.
    Raises `SwitchFailedError` when the part offers no such edit, or dfo-apis did not apply or
    describe it.
    """
    assert target.part is not None, "a target is described before it is edited"
    before = part_alternatives(target.part)
    option = before.option(option_id)
    if option is None or option.edit is None:
        raise SwitchFailedError(
            f"Search does not offer {label} for this source.", code=_OPTION_UNAVAILABLE
        )
    try:
        answer = await edited_answer(ready_edit(option.edit))
    except EditNotAppliedError as exc:
        logger.info("plan switch not applied: pin=%s code=%s: %s", target.pin, exc.code, exc)
        if exc.retryable or exc.code in (APIS_UNAVAILABLE, UPSTREAM_UNAVAILABLE):
            failure = "unanswered"
        elif exc.code in _SCOPE_REFUSALS:
            failure = "refused"
        else:
            failure = "empty"
        raise _compile_failed(failure, label=label, code=exc.code) from exc
    (part,) = answer["parts"]
    spec_id = dataset_id(part)
    if spec_id is None:
        raise _compile_failed("empty", label=label, code=SCOPE_CHOICE_NOT_APPLIED)
    digest = await recorded_answer_digest(
        answer, skill_descriptions={}, held=held_part_records(state)
    )
    (summary,) = digest.get("part_digests") or [{}]
    summary["variable"] = target.reading.text
    summary["choice_base"] = _choice_base(target.reading)
    origin = target.block or own_block(state, target.dataset) or entry_block(target.part)
    _keep_names(digest, origin=origin)
    mark_settled_axes(digest, settled_after_edit(before, moved=(axis,)))
    settled = target.reading.planner_axes if target.block is None else planner_axes(target.block)
    mark_planner_axes(digest, set(settled) - {axis})
    return _Edited(
        target=target,
        answer=answer,
        spec_id=spec_id,
        digest=digest,
        renamed=_relabelled(origin, summary["spec_block"]),
    )


def _keep_names(digest: dict[str, Any], *, origin: Mapping[str, Any] | None) -> None:
    """Give the block of `digest` the names the parties of `origin` had."""
    for summary in digest.get("part_digests") or ():
        if origin is not None and summary.get("spec_block") is not None:
            summary["spec_block"] = with_switched_names(summary["spec_block"], origin=origin)


def _relabelled(origin: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, str]:
    """The new label of each named set, by the label `origin` gives the same set, where the two
    differ.
    """
    before, after = readable_source(origin), readable_source(block)
    if before is None or after is None:
        return {}
    return {
        old.label: new.label
        for old, new in paired_sets(before.groups, after.groups)
        if new is not None and new.label != old.label
    }


def _with_set_names(
    requirement: DatasetRequirement, renamed: Mapping[str, str], *, plan: PlannerPlan
) -> DatasetRequirement:
    """`requirement` with each set it names relabelled, since a label may count parties the option
    changed ("the 54 countries in Africa"). A name a calculation of `plan` states too stays,
    since both name one set.
    """
    stated = "".join(
        one.model_dump_json()
        for one in plan.evidence_requirements
        if not isinstance(one, DatasetRequirement)
    )
    entities = tuple(
        entity.model_copy(update={"name": renamed[entity.name]})
        if entity.name in renamed and json.dumps(entity.name, ensure_ascii=False) not in stated
        else entity
        for entity in requirement.entities
    )
    return requirement.model_copy(update={"entities": entities})


def _choice_base(reading: SearchReading) -> str | None:
    """The dataset the choice ids of `reading` name. The reading a switch stores keeps it, so each
    choice keeps its id.
    """
    return reading.choice_base or reading.spec_id


async def _switched_by_edit(
    ctx: NodeCtx[GraphEvent],
    plan: PlannerPlan,
    targets: Sequence[_EditTarget],
    *,
    axis: str,
    choice_id: str,
    option_id: str,
    label: str,
    planner: PlannerModel,
    surface: ToolSurface,
) -> dict[str, Any]:
    """The `approve` payload of `plan` revised for the switch of `targets`' sources to `option_id`
    on `axis`.

    Each requirement pinning a switched source is re-pinned, or an axis alignment's input alone
    where the row is its. Raises `SwitchFailedError` with the note to show.
    """
    state = cast(SessionState, ctx.state)
    targets = await run_together(_described(target, surface, label=label) for target in targets)
    first = part_alternatives(targets[0].part or {}).option(option_id)
    label = first.label if first is not None else label
    switched = await run_together(
        _edited(target, state=state, axis=axis, option_id=option_id, label=label)
        for target in targets
    )
    sources = PIN_SOURCES_SLOT.read(state)
    PIN_SOURCES_SLOT.write(
        state,
        {
            **sources,
            **{
                item.spec_id: _pin_source(
                    sources.get(item.target.pin), item.digest, item.target.reading
                ).model_copy(update={"answer": dict(item.answer["parts"][0])})
                for item in switched
            },
        },
    )
    codes = {
        item.spec_id: frozenset(answer_exact_codes(item.answer["parts"][0])) for item in switched
    }
    renamed = {item.spec_id: item.renamed for item in switched}
    stated = statement_of(plan, state)
    moved_to = {item.target.pin: item.spec_id for item in switched if item.target.moved_for is None}
    taken_over = {
        item.target.moved_for: item.spec_id
        for item in switched
        if item.target.moved_for is not None
    }
    requirements = [
        _with_set_names(
            repinned(requirement, new, codes[new]), renamed[new], plan=stated
        ).model_dump(mode="json")
        for requirement in stated.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
        and (
            new := taken_over.get(requirement.id) or moved_to.get(requirement.source_spec_id or "")
        )
        is not None
    ]
    revised = await planner.revise(
        ctx=ctx,
        prior_plan=plan.model_dump(mode="json"),
        evidence_requirements=requirements,
        inherits={item.spec_id: item.target.pin for item in switched},
    )
    if "plan" not in revised:
        refused = revised.get("refused") or {}
        logger.warning("plan switch not revised: %s", refused)
        code = str(refused.get("code") or SCOPE_CHOICE_NOT_APPLIED)
        raise SwitchFailedError(
            str(refused.get("reason") or f"The plan could not be revised to count {label}."),
            code=code,
            retryable=code in RETRYABLE_REVISION_CODES,
        )
    revised_plan = PlannerPlan.model_validate(revised["plan"])
    ctx.state["plan"] = revised_plan.model_dump_json()
    repinned_program(ctx.state, plan, revised_plan, requirements)
    for item in switched:
        store_search(
            ctx.state,
            item.digest,
            asked=[item.target.reading.asked_roles],
            held_open=[item.target.reading.open_roles],
        )
    logger.info(
        "plan switched by edit: choice_id=%s option_id=%s sources=%d version=%d",
        choice_id,
        option_id,
        len(switched),
        revised_plan.version,
    )
    restated = statement_of(revised_plan, state)
    pins = {item.spec_id for item in switched}
    moved: dict[str, dict[str, str]] = {}
    for item in switched:
        after = part_alternatives(item.answer["parts"][0])
        before = part_alternatives(item.target.part or {})
        for entry in moved_alternatives(before, after, switched=axis):
            row = _row_on(revised_plan, item.spec_id, entry["axis"], switched=pins, stated=restated)
            moved.setdefault(
                row,
                {
                    "choice_id": row,
                    "from_label": entry["from_label"],
                    "to_label": entry["to_label"],
                    "reason": entry["reason"],
                },
            )
    return plan_card(revised_plan, summary=revised["summary"], moved=list(moved.values()))


def _row_on(
    plan: PlannerPlan, spec_id: str, axis: str, *, switched: Collection[str], stated: PlannerPlan
) -> str:
    """The card's id for the row of `axis` on the switched dataset: `plan`'s row for it, else the id
    such a row would have over every switched source, else the axis's id on the dataset.
    """
    decision = next(
        (
            decision
            for decision in plan.decisions
            if decision.scope is not None
            and decision.scope.axis == axis
            and decision.fixes is not None
            and decision.fixes.source_spec_id == spec_id
        ),
        None,
    )
    if decision is not None:
        return row_choice_id(plan, decision)
    return pinned_choice_id(stated, switched, axis) or f"{spec_id}:{axis}"


async def _switched_count(
    ctx: NodeCtx[GraphEvent],
    plan: PlannerPlan,
    decision: Decision,
    *,
    choice_id: str,
    option_id: str,
    planner: PlannerModel,
) -> dict[str, Any]:
    """The `approve` payload of `plan` revised for a switch of its count row.

    Each pin's other count is a dataset Search already named beside it, so no edit is posted. A
    count without a block on record is described, so a later switch of the unit row can read its
    unit offer. Every requirement stating any of the pins is re-pinned in one revision, with the
    user's pick held, so the measure decision admission writes is the user's.

    Raises `SwitchFailedError` when a pin has no such count on record, no requirement states a pin,
    or the revision is refused.
    """
    state = cast(SessionState, ctx.state)
    to_origin = {
        copy.spec_id: copy.windowed_from for copy in WINDOWED_PINS_SLOT.read(state).values()
    }
    label = next(
        (o for o in count_options(plan, decision) if decision_option_id(o) == option_id), None
    )
    if label is None:
        raise SwitchFailedError(
            f"Search does not offer {option_id} for this source.", code=_OPTION_UNAVAILABLE
        )
    moves: dict[str, str] = {}
    for member in listed_together(plan, decision.slot) or (decision,):
        assert member.fixes is not None and member.fixes.source_spec_id is not None
        pinned = member.fixes.source_spec_id
        pin = to_origin.get(pinned, pinned)
        new = _count_spec_ids(ctx, pin).get(label)
        if new is None or new == pin:
            raise SwitchFailedError(
                f"Search does not offer {label} for this source.", code=_OPTION_UNAVAILABLE
            )
        moves[pin] = new
    stated = statement_of(plan, state)
    blocks = ORCHESTRATOR_SPECS_SLOT.read(ctx.state)
    earlier = earlier_blocks()
    readings = _readings(ctx)
    held = _blocks_held(ctx)
    described = {
        new: await _described_count(
            new,
            reading=_reading_of(readings, pin),
            origin=held.get(pin) or earlier(pin),
            label=label,
            held=held_part_records(cast(SessionState, ctx.state)),
        )
        for pin, new in moves.items()
        if _undescribed(held.get(pin) or earlier(pin), blocks.get(new) or earlier(new))
    }
    requirements: list[dict[str, Any]] = []
    for requirement in stated.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement):
            continue
        new = moves.get(requirement.source_spec_id or "")
        if new is None:
            continue
        if new in described:
            (summary,) = described[new]["part_digests"]
            block = summary["spec_block"]
        else:
            block = blocks.get(new) or earlier(new)
        requirements.append(repinned(requirement, new, exact_codes(block)).model_dump(mode="json"))
    if {r["source_spec_id"] for r in requirements} != set(moves.values()):
        raise _choice_gone()
    revised = await planner.revise(
        ctx=ctx,
        prior_plan=plan.model_dump(mode="json"),
        evidence_requirements=requirements,
        inherits={new: pin for pin, new in moves.items()},
        picked=tuple(moves.values()),
    )
    if "plan" not in revised:
        refused = revised.get("refused") or {}
        logger.warning("plan count switch not revised: %s", refused)
        code = str(refused.get("code") or SCOPE_CHOICE_NOT_APPLIED)
        raise SwitchFailedError(
            str(refused.get("reason") or f"The plan could not be revised to count {label}."),
            code=code,
            retryable=code in RETRYABLE_REVISION_CODES,
        )
    revised_plan = PlannerPlan.model_validate(revised["plan"])
    ctx.state["plan"] = revised_plan.model_dump_json()
    repinned_program(ctx.state, plan, revised_plan, requirements)
    for digest in described.values():
        store_search(ctx.state, digest)
    logger.info(
        "plan count switched: choice_id=%s moves=%s version=%d",
        choice_id,
        moves,
        revised_plan.version,
    )
    return plan_card(revised_plan, summary=revised["summary"], moved=[])


def _undescribed(pinned: Mapping[str, Any] | None, block: Mapping[str, Any] | None) -> bool:
    """Whether the count a switch moves a pin to has to be described: the pin's block keeps a `/v2`
    part, and the count has no block, or only the part's `measure` alternative, which lists no
    unit offer.
    """
    if answered_part(pinned) is None:
        return False
    entry = None if block is None else block.get(ANSWER_ENTRY_KEY)
    return block is None or (isinstance(entry, Mapping) and entry.get("status") is None)


def _reading_of(readings: Sequence[SearchReading], pin: str) -> SearchReading | None:
    return next((reading for reading in readings if reading.spec_id == pin), None)


async def _described_count(
    dataset: str,
    *,
    reading: SearchReading | None,
    origin: Mapping[str, Any] | None,
    label: str,
    held: PartRecords | None = None,
) -> dict[str, Any]:
    """The digest describing `dataset`, a count a switch moves a pin to, keeping the words and
    choice base of the pin's reading and the names of its block. Raises `SwitchFailedError` when
    dfo-apis did not describe it.
    """
    try:
        described = await described_answer(dataset)
    except EditNotAppliedError as exc:
        logger.info("count switch not described: dataset=%s code=%s: %s", dataset, exc.code, exc)
        unanswered = exc.retryable or exc.code in (APIS_UNAVAILABLE, UPSTREAM_UNAVAILABLE)
        raise _compile_failed(
            "unanswered" if unanswered else "empty", label=label, code=exc.code
        ) from exc
    held = held or PartRecords()
    if described.definition is not None:
        held = held.model_copy(
            update={"definitions": {**held.definitions, dataset: described.definition}}
        )
    digest = await recorded_answer_digest(described.answer, skill_descriptions={}, held=held)
    if reading is not None:
        (summary,) = digest.get("part_digests") or [{}]
        summary["variable"] = reading.text
        summary["choice_base"] = _choice_base(reading)
    _keep_names(digest, origin=origin)
    return digest


async def _switched_unit(
    ctx: NodeCtx[GraphEvent],
    plan: PlannerPlan,
    slot: str,
    *,
    option_id: str,
    unit: object,
    planner: PlannerModel,
    surface: ToolSurface,
) -> dict[str, Any]:
    """The `approve` payload of `plan` revised for a switch of its unit row to the unit picked.

    Each pin of the requirements citing the row is re-read in the unit, and each requirement is
    re-pinned to its pin's read in one revision. A part the plan has not absorbed is re-read too,
    and recorded for a later plan once the revision lands.

    Raises `SwitchFailedError`: not retryable when the plan has no such row or the unit is outside
    its offer or already chosen, else as Search's or the revision's refusal says. One pin Search
    cannot read fails the whole switch.
    """
    state = cast(SessionState, ctx.state)
    if not any(d.slot == slot for d in plan.decisions):
        raise _choice_gone()
    stated = statement_of(plan, state)
    covered = [
        requirement
        for requirement in stated.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and slot in requirement.decision_ids
    ]
    if not covered:
        raise _choice_gone()
    offer = unit_row_offers(state, stated).get(slot)
    if offer is None:
        raise _unit_not_switchable()
    picked = _picked_unit(offer, option_id=option_id, unit=unit)
    if picked == offer.start:
        raise _already_chosen()
    held = stated_unit(picked)
    if held is None:
        raise _unit_unavailable(picked, offer)
    pins = unit_rows(stated)[slot]
    lead = slot.removeprefix(UNIT_SLOT_PREFIX)
    served = units_served(state)
    outside = {
        part: served[part].spec_id
        for part in unabsorbed_parts(
            stated,
            slot,
            [part for part, one in served.items() if one.row == lead],
            rows=absorbed_rows(state),
        )
    }
    unread = [one for one in dict.fromkeys(outside.values()) if one not in pins]
    series = [*pins, *unread]
    readings = _readings(ctx)
    reads = await run_together(
        [
            *(_reread_pin(ctx, pin, picked, surface=surface, readings=readings) for pin in pins),
            *(
                _reread_unread(ctx, one, picked, surface=surface, readings=readings)
                for one in unread
            ),
        ]
    )
    refused = next((read for read in reads if isinstance(read, UnitRefused)), None)
    if refused is not None:
        raise SwitchFailedError(
            refused.reason,
            code=refused.code or _OPTION_UNAVAILABLE,
            retryable=refused.retryable,
        )
    read_as = {
        one: read
        for one, read in zip(series, reads, strict=True)
        if isinstance(read, UnitResubmitted)
    }
    moves = {pin: read.spec_id for pin, read in read_as.items() if pin in pins}
    await _hold_read_sources(ctx, read_as)
    blocks = ORCHESTRATOR_SPECS_SLOT.read(ctx.state)
    earlier = earlier_blocks()
    requirements: list[dict[str, Any]] = []
    for requirement in covered:
        new = moves.get(requirement.source_spec_id or "")
        moved = (
            repinned(requirement, new, exact_codes(blocks.get(new) or earlier(new)))
            if new is not None and new != requirement.source_spec_id
            else requirement
        )
        requirements.append(moved.model_copy(update={"unit": held}).model_dump(mode="json"))
    revised = await planner.revise(
        ctx=ctx,
        prior_plan=plan.model_dump(mode="json"),
        evidence_requirements=requirements,
        inherits={new: old for old, new in moves.items() if new != old},
        units={slot: held},
    )
    words = unit_phrase(picked, offer)
    if "plan" not in revised:
        refused_revision = revised.get("refused") or {}
        logger.warning("plan unit switch not revised: %s", refused_revision)
        code = str(refused_revision.get("code") or SCOPE_CHOICE_NOT_APPLIED)
        raise SwitchFailedError(
            str(refused_revision.get("reason") or f"The plan could not be revised to {words}."),
            code=code,
            retryable=code in RETRYABLE_REVISION_CODES,
        )
    revised_plan = PlannerPlan.model_validate(revised["plan"])
    ctx.state["plan"] = revised_plan.model_dump_json()
    repinned_program(ctx.state, plan, revised_plan, requirements)
    record_units_reread(
        state,
        {
            part: (read_as[fetched].spec_id, held)
            for part, fetched in outside.items()
            if fetched in read_as
        },
    )
    user_prices(
        state,
        [*pins, *outside, *outside.values(), *(read.spec_id for read in read_as.values())],
        picked,
    )
    logger.info(
        "plan unit switched: slot=%s unit=%s moves=%s version=%d",
        slot,
        unit_option_id(picked),
        moves,
        revised_plan.version,
    )
    return plan_card(revised_plan, summary=revised["summary"], moved=[])


async def _reread_pin(
    ctx: NodeCtx[GraphEvent],
    pin: str,
    unit: UnitChoice,
    *,
    surface: ToolSurface,
    readings: Sequence[SearchReading],
) -> UnitResubmitted | UnitRefused | None:
    """Search's read of the series `pin` in `unit`, `None` when it is served in `unit` as it stands.

    It is posted from its newest reading, so its words and roles stand, else from its block. A pin a
    count switch moved has neither, so its block is the `/v2` alternative the series' part offers it
    as. Raises `SwitchFailedError`, not retryable, when no block on record states `pin`.
    """
    state = cast(SessionState, ctx.state)
    block = pin_block(state, pin)
    if block is None:
        raise _unit_not_switchable()
    if served_unit(block) == unit:
        return None
    source = counted_from(state, pin) if own_block(state, pin) is None else None
    reading = next((r for r in readings if r.spec_id == (source or pin)), None)
    label = (reading.text if reading is not None else None) or pin
    return await reread_in_unit(
        state, surface, reading=reading, block=block, unit=unit, label=label
    )


async def _reread_unread(
    ctx: NodeCtx[GraphEvent],
    series: str,
    unit: UnitChoice,
    *,
    surface: ToolSurface,
    readings: Sequence[SearchReading],
) -> UnitResubmitted | UnitRefused | None:
    """`_reread_pin` for a series the plan does not read, `None` also when no block states it or
    Search refuses it for good, so that such a part cannot hold the switch back.

    A refusal the same switch can escape is returned, so the switch fails and can be asked again,
    and a passing fault does not leave the part off the row.
    """
    if pin_block(cast(SessionState, ctx.state), series) is None:
        return None
    read = await _reread_pin(ctx, series, unit, surface=surface, readings=readings)
    if isinstance(read, UnitRefused):
        return read if read.retryable else None
    return read


async def _hold_read_sources(
    ctx: NodeCtx[GraphEvent], reads: Mapping[str, UnitResubmitted]
) -> None:
    """Hold each series Search read as a pin source, in place of the pin's. Discovery reads the
    re-pinned dataset from that block, since a search for its identity alone does not find a
    series Search answered for scope entries.
    """
    state = cast(SessionState, ctx.state)
    sources = PIN_SOURCES_SLOT.read(state)
    readings = _readings(ctx)
    read = {
        pin: (result, reading)
        for pin, result in reads.items()
        if (reading := next((r for r in readings if r.spec_id == result.spec_id), None)) is not None
    }
    digests = await run_together(
        recorded_answer_digest(
            {"parts": [dict(result.part)]},
            skill_descriptions={},
            held=held_part_records(state),
        )
        for result, _ in read.values()
    )
    for pin, digest in zip(read, digests, strict=True):
        _keep_names(digest, origin=pin_block(state, pin))
    held: dict[str, PinSource] = {
        result.spec_id: _pin_source(sources.get(pin), digest, reading)
        for (pin, (result, reading)), digest in zip(read.items(), digests, strict=True)
    }
    if held:
        PIN_SOURCES_SLOT.write(state, {**sources, **held})
    for digest in digests:
        hold_currencies(state, digest.get("currencies"))


def _picked_unit(offer: UnitOffer, *, option_id: str, unit: object) -> UnitChoice:
    """The unit a switch picks: `unit`, which `option_id` must name, else the unit the row lists
    under `option_id`. Raises `SwitchFailedError`, not retryable, when it is no unit or outside
    `offer`.
    """
    if unit is not None:
        try:
            picked = UnitChoice.model_validate(unit)
        except ValidationError:
            raise SwitchFailedError(
                "That unit is not one the plan can be stated in.", code=_OPTION_UNAVAILABLE
            ) from None
        if unit_option_id(picked) != option_id:
            raise SwitchFailedError("That unit is not the option picked.", code=_OPTION_UNAVAILABLE)
    else:
        if (found := row_units(offer).get(option_id)) is None:
            raise SwitchFailedError(
                "That unit is not offered for these figures.", code=_OPTION_UNAVAILABLE
            )
        picked = found
    if (refusal := offered_unit_refusal(offer, picked)) is not None:
        raise _unit_unavailable(picked, offer, refusal)
    return picked


def _unit_unavailable(
    unit: UnitChoice, offer: UnitOffer, refusal: str | None = None
) -> SwitchFailedError:
    why = f": {refusal}" if refusal is not None else ""
    return SwitchFailedError(
        f"Search does not offer {unit_phrase(unit, offer)} for these figures{why}.",
        code=_OPTION_UNAVAILABLE,
    )


def _unit_not_switchable() -> SwitchFailedError:
    """The refusal for a row under a part's prices slot, or a unit row whose requirements state no
    one unit or pin a series with no block on record.
    """
    return SwitchFailedError(
        "This plan's unit cannot be changed here. Ask for the unit you want.",
        code=SCOPE_CHOICE_NOT_APPLIED,
    )


def _already_chosen() -> SwitchFailedError:
    return SwitchFailedError("That choice is already on the plan.", code=SCOPE_CHOICE_NOT_APPLIED)


def _count_spec_ids(ctx: NodeCtx[GraphEvent], pin: str) -> dict[str, str]:
    """Each count `pin` may be counted as, by label, with its spec_id. Empty when no block on record
    names them.

    A pin that is itself one of the other counts may have no block, as when the planner pinned it
    from the source that offered it. The counts are then read from a source that offers `pin`.
    """
    blocks = _blocks_held(ctx)
    if pin not in blocks and (own := earlier_blocks()(pin)) is not None:
        blocks[pin] = own
    offers: list[tuple[str, Mapping[str, Any]]] = [(pin, blocks[pin])] if pin in blocks else []
    offers += [(spec_id, block) for spec_id, block in blocks.items() if spec_id != pin]
    for spec_id, block in offers:
        try:
            elected = block_source(block).elected_measure
        except ValueError:
            continue
        if elected is None:
            continue
        counts = {elected.label: spec_id} | {
            other.label: other.spec_id for other in elected.other_counts()
        }
        if pin in counts.values():
            return counts
    return {}


def _blocks_held(ctx: NodeCtx[GraphEvent]) -> dict[str, Mapping[str, Any]]:
    """The block of each source the planner has, then of each this turn's searches returned, by
    spec_id.
    """
    state = cast(SessionState, ctx.state)
    earlier = earlier_blocks()
    blocks = {
        spec_id: block
        for spec_id, source in held_sources(state).items()
        if (block := source.spec_block(spec_id, earlier)) is not None
    }
    for spec_id, block in ORCHESTRATOR_SPECS_SLOT.read(ctx.state).items():
        blocks.setdefault(spec_id, block)
    return blocks


def _readings(ctx: NodeCtx[GraphEvent]) -> list[SearchReading]:
    """Newest first: this turn's, then earlier turns'."""
    readings: list[SearchReading] = []
    for item in reversed(conversation_readings(ctx.state)):
        try:
            readings.append(SearchReading.model_validate(item))
        except ValidationError:
            continue
    return readings


def _choice_gone() -> SwitchFailedError:
    return SwitchFailedError("That choice is no longer on the plan.", code=SCOPE_CHOICE_NOT_APPLIED)


def _record_gone() -> SwitchFailedError:
    return SwitchFailedError(
        "Search's record of this source is gone.", code=SCOPE_CHOICE_NOT_APPLIED
    )


def _stated_reading(stated: PlannerPlan, *, pin: str) -> SearchReading:
    """`pin`, which no reading names, read as the requirements pinning it state it.

    A switch re-pins all of them and stores one reading, so they must agree. Raises
    `SwitchFailedError` when none pins `pin`, or they name it in different words or parties.
    """
    worded = {
        (requirement.measure, *requirement_parties(requirement))
        for requirement in stated.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id == pin
    }
    if not worded:
        raise _record_gone()
    if len(worded) > 1:
        raise SwitchFailedError(
            "This source is read in different words across the plan, so it cannot be "
            "switched for all of them at once.",
            code=SCOPE_CHOICE_NOT_APPLIED,
        )
    ((text, asked_roles, open_roles),) = worded
    return SearchReading(
        text=text,
        status="definite",
        spec_id=pin,
        asked_roles=asked_roles,
        open_roles=open_roles,
    )


# The sentence the card shows, and whether the same switch can succeed if asked again.
_COMPILE_FAILURES: dict[str, tuple[str, bool]] = {
    "unanswered": ("Search could not count {label} just now.", True),
    "refused": ("Search cannot count {label} for this source.", False),
    "empty": ("Search holds no data counted as {label} here.", False),
}


def _compile_failed(failure: str, *, label: str, code: str) -> SwitchFailedError:
    sentence, retryable = _COMPILE_FAILURES[failure]
    return SwitchFailedError(sentence.format(label=label), code=code, retryable=retryable)


def _pin_source(
    replaced: PinSource | None, digest: Mapping[str, Any], reading: SearchReading
) -> PinSource:
    """The pin source of a switched dataset, in place of the one it replaces.

    It keeps none of the replaced source's warnings: discovery lists a pin's rows only once a search
    asking the requirement's roles and years dropped nothing, and the edit posts no text for Search
    to drop.
    """
    (part,) = digest["part_digests"]
    block = part["spec_block"]
    dataset = dataset_id(answered_part(block) or {})
    definition = (digest.get("definitions") or {}).get(dataset)
    records: dict[str, Any] = {
        "definition": dict(definition) if definition is not None else None,
    }
    if replaced is None:
        return PinSource(block=block, settled=True, asked_roles=reading.asked_roles, **records)
    return replaced.model_copy(
        update={"block": block, "earlier_turn": False, "warnings": (), **records}
    )


async def apply_stored_choice(
    ctx: NodeCtx[GraphEvent],
    *,
    choice_id: str,
    option_id: str,
    spec_id: str,
    surface: ToolSurface,
    fetch: Callable[..., Awaitable[dict[str, Any]]],
    record_step: Callable[..., None] | None,
) -> dict[str, str]:
    """Apply a chip: move a choice of the conversation's newest reading to `option_id`, fetch the
    result, and return the hand-back the agent answers from.

    It is fetched once for each way the answer fetched the reading, with that fetch's arguments, so
    the chip changes the chosen option alone. The chip is recorded as applied only once every fetch
    returned data.

    A chip that cannot be applied, such as one whose reading is no longer the newest, fetches
    nothing, fails its step and hands back the note a plan-card switch shows.
    """
    if is_count_choice(choice_id):
        return await _apply_other_count(
            ctx,
            choice_id=choice_id,
            option_id=option_id,
            spec_id=spec_id,
            fetch=fetch,
            record_step=record_step,
        )
    args = _Pick(choice_id=choice_id, option_id=option_id)
    reading, choice = stored_choice(conversation_readings(ctx.state), choice_id) or (None, None)
    option = choice.alternatives.option(option_id) if choice is not None else None
    label = option.label if option is not None else option_id
    try:
        if reading is None or choice is None:
            raise SwitchFailedError(
                "That choice is no longer on this answer.", code=SCOPE_CHOICE_NOT_APPLIED
            )
        if reading.spec_id != spec_id:
            raise SwitchFailedError(CHIP_STALE_NOTE, code=SCOPE_CHOICE_NOT_APPLIED)
        if option is None or option_id == choice.active or option.status == "unavailable":
            raise SwitchFailedError(
                f"Search does not offer {label} for this source.", code=_OPTION_UNAVAILABLE
            )
        assert reading.spec_id is not None
        target = await _described(
            _EditTarget(pin=reading.spec_id, reading=reading, dataset=reading.spec_id),
            surface,
            label=label,
        )
        switched = await _edited(
            target,
            state=cast(SessionState, ctx.state),
            axis=choice.axis,
            option_id=option_id,
            label=label,
        )
    except SwitchFailedError as exc:
        return _not_applied(record_step, args=args, label=label, error=exc)
    store_search(
        ctx.state,
        switched.digest,
        asked=[reading.asked_roles],
        held_open=[reading.open_roles],
    )
    try:
        fetched = await _fetched(ctx, fetch, spec_id=switched.spec_id, reading=reading, label=label)
    except SwitchFailedError as exc:
        return _not_applied(record_step, args=args, label=label, error=exc)
    ORCHESTRATOR_APPLIED_SLOT.write(
        ctx.state,
        {
            **args,
            "from_option_id": choice.active,
            "spec_id": switched.spec_id,
        },
    )
    logger.info(
        "scope choice applied: choice_id=%s option_id=%s from=%s",
        choice_id,
        option_id,
        choice.active,
    )
    _apply_step(
        record_step,
        args=args,
        result={"outcome": "ok", "frame_refs": [], "summary": f"counting {label}"},
    )
    held = choice.alternatives.active
    assert target.part is not None
    moved = [
        f"Search also moved {entry['from_label']} to {entry['to_label']}: {entry['reason']}"
        for entry in moved_alternatives(
            part_alternatives(target.part),
            part_alternatives(switched.answer["parts"][0]),
            switched=choice.axis,
        )
    ]
    lead = (
        f"The user chose to count "
        f"{quoted_value(reading.text or reading.sentence or spec_id, cap=False)} as {label}"
        f"{f' in place of {held.label}' if held is not None else ''}. Search counted it again "
        f"as {switched.spec_id}, and its data was fetched for you below, once for each way the "
        "answer fetched it. Answer the user's last "
        "question again from these figures and say what the change did to them. Search and "
        "plan are not available this turn."
    )
    return {
        "status": f"Counting {label}",
        "text": "\n".join([lead, *moved, *(json.dumps(result) for result in fetched)]),
    }


async def _apply_other_count(
    ctx: NodeCtx[GraphEvent],
    *,
    choice_id: str,
    option_id: str,
    spec_id: str,
    fetch: Callable[..., Awaitable[dict[str, Any]]],
    record_step: Callable[..., None] | None,
) -> dict[str, str]:
    """Apply a count chip: fetch the other count, a dataset Search already named, once for each way
    the answer fetched the part.

    It is recorded as applied only once every fetch returned data. A chip whose part reads another
    count than `spec_id`, or whose option is not offered, fetches nothing and fails its step.
    """
    args = _Pick(choice_id=choice_id, option_id=option_id)
    counted = stored_count(conversation_readings(ctx.state), choice_id)
    reading = counted.reading if counted is not None else None
    other = (
        next((o for o in reading.alternatives if o.spec_id == option_id), None)
        if reading is not None
        else None
    )
    label = other.label if other is not None else option_id
    try:
        if counted is None or reading is None:
            raise SwitchFailedError(
                "That choice is no longer on this answer.", code=SCOPE_CHOICE_NOT_APPLIED
            )
        if reading.spec_id != spec_id or counted.current != spec_id:
            raise SwitchFailedError(CHIP_STALE_NOTE, code=SCOPE_CHOICE_NOT_APPLIED)
        if other is None:
            raise SwitchFailedError(
                f"Search does not offer {label} for this source.", code=_OPTION_UNAVAILABLE
            )
        fetched = await _fetched(ctx, fetch, spec_id=option_id, reading=reading, label=label)
    except SwitchFailedError as exc:
        return _not_applied(record_step, args=args, label=label, error=exc)
    ORCHESTRATOR_APPLIED_SLOT.write(
        ctx.state, {**args, "from_option_id": spec_id, "spec_id": option_id}
    )
    logger.info(
        "count choice applied: choice_id=%s option_id=%s from=%s", choice_id, option_id, spec_id
    )
    _apply_step(
        record_step,
        args=args,
        result={"outcome": "ok", "frame_refs": [], "summary": f"counting {label}"},
    )
    held = f" in place of {reading.counted_as}" if reading.counted_as else ""
    lead = (
        f"The user chose to count "
        f"{quoted_value(reading.text or reading.sentence or spec_id, cap=False)} as {label}"
        f"{held}. Search names that count as {option_id}, and its data was fetched for you "
        "below, once for each way the answer fetched it. Answer the user's last question "
        "again from these figures and say what the change did to them. Search and plan are "
        "not available this turn."
    )
    return {
        "status": f"Counting {label}",
        "text": "\n".join([lead, *(json.dumps(result) for result in fetched)]),
    }


# `fetch` words these "Fetch it again" and states no retry mode.
_RETRYABLE_FETCH_CODES = frozenset(
    {HarnessCode.TRANSIENT_UNAVAILABLE.value, HarnessCode.DEADLINE_EXCEEDED.value}
)


async def _fetched(
    ctx: NodeCtx[GraphEvent],
    fetch: Callable[..., Awaitable[dict[str, Any]]],
    *,
    spec_id: str,
    reading: SearchReading,
    label: str,
) -> list[dict[str, Any]]:
    """The results of fetching `spec_id` once for each way the answer fetched `reading`, one after
    another.

    Raises `SwitchFailedError` at the first fetch refused, retryable when its retry mode or code
    says the same fetch can pass later. A fetch that raised has its answer under
    `SwitchFailedError.answer`.
    """
    fetched: list[dict[str, Any]] = []
    for shaped in (reading.fetch.args if reading.fetch is not None else ()) or ({},):
        result = await fetch(
            spec_id=spec_id,
            call=OrchestratorCall(state=ctx.state, turn_id=turn_id(ctx.key)),
            **shaped,
        )
        code = result.get("code")
        if code:
            retryable = (
                result.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY
                or code in _RETRYABLE_FETCH_CODES
            )
            raise SwitchFailedError(
                f"The data counted as {label} could not be fetched"
                f"{' just now' if retryable else ''}.",
                code=str(code),
                retryable=retryable,
                answer=result if code == HarnessCode.RAISED else None,
            )
        fetched.append(result)
    return fetched


def _not_applied(
    record_step: Callable[..., None] | None,
    *,
    args: _Pick,
    label: str,
    error: SwitchFailedError,
) -> dict[str, str]:
    """Fail the chip's step with `error`, and return the hand-back telling the agent so, with the
    answer of a fetch that raised.
    """
    note = str(error)
    logger.info(
        "scope choice not applied: choice_id=%s option_id=%s code=%s",
        args["choice_id"],
        args["option_id"],
        error.code,
    )
    _apply_step(
        record_step,
        args=args,
        result={
            "outcome": "refusal",
            "refusal": {
                "code": error.code,
                "retry_mode": "retry_after_delay" if error.retryable else "do_not_retry",
                "fix": None,
                "message": note,
            },
        },
    )
    lead = (
        f"The user asked to count {label}, and it was not applied: {note} Tell the "
        "user so in a sentence. The earlier answer stands."
    )
    raised = [json.dumps(error.answer)] if error.answer is not None else []
    return {"status": f"Counting {label}", "text": "\n".join([lead, *raised])}


def _apply_step(
    record_step: Callable[..., None] | None, *, args: _Pick, result: dict[str, Any]
) -> None:
    if record_step is not None:
        record_step(
            tool=APPLY_CHOICE_STEP_TOOL,
            args=dict(args),
            result=result,
            step_id=APPLY_CHOICE_STEP_TOOL,
        )
