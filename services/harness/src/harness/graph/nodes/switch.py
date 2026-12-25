"""The `switch` node: a scope choice on the plan card moved to another option, in code.

The `approve` node routes an answer carrying `switch` here. The node reads
the decision the user switched and every decision the card lists with it
(`harness.cards.plan_card.display.listed_together`), and for each the source it pins
and the `/v2` part that source holds. A source holding none is described on route 4
first, through data-mcp's `resolve_definition`
(`harness.pipeline.translation.discovery.resolution.resolve_definition`), so it holds
one. The part lists the option the user picked with its ready route 5 edit
(`harness.plan.search.alternatives.part_alternatives`), which the switch posts as it
is and describes (`harness.plan.search.dataset_edit.edited_answer`); the harness
builds no identity, entry or group. The dataset the edit stores is the switched pin.
The plan pins it, and its reading and pin source state the dataset over
the years the question asked for. Admission finds it on record through
its saved pin source (`harness.plan.state.plan_slots.identity_on_record`), so where the
plan reads it over a window of its own, admission copies it over that
window (`harness.agents.planner.submit.chain._window_pins`) and the translation resolves
the copy. The turn keeps Search's answers
(`harness.pipeline.translation.discovery.resolution.resolving_once`), so a switch repeating one the
turn made posts nothing. The
plan is then revised by the planner adapter with no model call
(`harness.graph.interfaces.PlannerModel.revise`): each requirement pinning a
switched source pins the compiled one, the decisions follow their pins,
and the plan compiles again. The node stores each new reading, so later
searches carry the switch, and offers the revised plan back to `approve`
with what else moved (`harness.plan.search.alternatives.moved_alternatives`).

The switch reads each requirement as the planner states it
(`harness.agents.planner.submit.pins.statement`): an input alignment moved onto another
pin's compile (`harness.plan.model.requirements.AlignedInput`) reads the pin it states. A switch
of that pin's row moves it with every other requirement stating the pin, and
admission aligns it again from the switched pin. The row of an axis alignment
moved for one input (`scope_<axis>_of_<requirement id>`) posts the compile's
scope (`harness.plan.state.plan_slots.compiled_pin`) and moves that input alone: the user
takes it over, so it pins the switched dataset as its own. Its words, roles
and every other choice stay those of the pin it states. Switched back to the
option its own pin counts, the input keeps that pin, since the user's pick
states the axis and alignment leaves a stated axis alone. A row of a pin no
reading names, such as a compile a requirement pins directly, posts the scope
of the block the card read the row from (`harness.plan.state.standing.held_sources`), under
the words and parties of the requirements stating the pin.

Each requirement the switch re-pins drops the source it stated
(`source`, `source_ref`, `source_exclude`, and `source_code` unless the new
dataset is exactly that series): the user chose the dataset, so its pin is
the requirement's identity, and text left behind would have discovery,
compile and the run's evidence check judge the new dataset against the old
one's name.

The card names a choice by its row's id (`harness.cards.plan_card.display.choice_id`),
which every switch of the conversation keeps.

A switch of the row stating how pins are counted
(`harness.cards.plan_card.display.count_choice_id`) moves every pin the row stands for
to its other count Search already named beside it, a dataset with a
definition on record, so it posts nothing to Search: every requirement
stating one of those pins is re-pinned to that pin's other count in one
revision, with the user's pick held (`_switched_count`).

A switch of the row stating the whole unit a unit question's answer holds
its parts to (`harness.pipeline.prices.unit_slot`) re-reads, in the unit
picked, each series the requirements citing the row pin
(`harness.graph.nodes.orchestrate.reread_in_unit`), which already carries any count
or scope switch of the card, and re-pins each of those requirements to its
own pin's read, stating that unit, in one revision (`_switched_unit`). A pin
Search cannot read in that unit fails the whole switch. A row stating a
part's whole unit under the part's own prices slot
(`harness.pipeline.prices.prices_slot`) cannot be switched, nor can a unit
row whose requirements state no one unit or pin a series with no block on
record (`harness.turn.slots.units.unit_row_offers`).

A switch Search refuses (`requested_option_unavailable`,
`conflicting_requested_options`), or one that fails anywhere else, offers
the unchanged plan again with `switch_failed` naming the option, the
refusal's code, one sentence saying why (`harness.cards.plan_card.sentence_tables.refusal_reason`
for a refused revision) and whether the same switch can succeed if asked again (`retryable`), and
leaves the plan, the planner's drafting state and the turn's readings as they were
(`_RESTORED_KEYS`). A switch the user stops ends the same way under `SWITCH_CANCELLED`, so the
card stays answerable: the revision runs under the turn's `StopScope`
(`harness.turn.node.NodeCtx.stop`), so the first Stop while it runs ends
the revision and the node returns its offer, which the loop writes with the
state put back. A second Stop ends the turn. A switch that raises closes
the turn with nothing it wrote stored.

A chip under an answer applies one option the same way, with no plan
(`apply_stored_choice`): the `seed` node describes the stored reading's dataset,
posts its part's ready edit for the option, stores the dataset the edit stores,
fetches it through the orchestrator's `fetch` tool and hands the result to
the agent, which answers from it with no search. A chip naming another
count of a part fetches that count, a dataset Search already named, with
no resubmit (`_apply_other_count`).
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
    spec_block_view,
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
from harness.plan.search.envelope import readable_source, with_switched_names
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

# The revision refusals a later switch to the same option can escape: the
# request ran out of wall-clock time, a search could not reach Search, a
# compile could not reach the calculation service, or Search's reader of the
# provider scope the user stated did not answer. Every other refusal of a
# revision, which calls no model, repeats.
RETRYABLE_REVISION_CODES = frozenset(
    {
        StopCode.TURN_WALL_TIME_SPENT.value,
        StopCode.DISCOVERY_UNAVAILABLE.value,
        ProblemCode.SURFACE_UNAVAILABLE.value,
        ProblemCode.STATED_SCOPE_UNAVAILABLE.value,
    }
)

# The tool name and step id the Activity feed shows a chip's application under.
APPLY_CHOICE_STEP_TOOL = "apply_choice"
# The code that step fails with when the chip cannot be applied; its message
# is the note `SwitchFailedError` carries.
SCOPE_CHOICE_NOT_APPLIED = "scope_choice_not_applied"
# The code of a switch the user stopped while it ran.
SWITCH_CANCELLED = "switch_cancelled"


class _Pick(TypedDict):
    """The option a chip picks: the choice and the option, as its step records them."""

    choice_id: str
    option_id: str


class SwitchFailedError(Exception):
    """A switch or chip that cannot be applied: `code` is the refusal's code,
    `reason`, the message, the one sentence saying why that the card shows
    under the choice, and `retryable` whether the same switch can succeed if
    asked again. `answer` is a chip's fetch that raised inside DFO, as the
    `fetch` tool answers a raise (`harness.tools.arguments.raised_answer`),
    handed to the agent as its own fetch would be."""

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
    """The `switch` node, revising with `planner` and posting through `definition_surface`."""

    async def switch(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """Apply the switch `node_input` carries (`{"switch": {"choice_id", "option_id"}}`,
        with `unit` on a unit row's switch) and offer the plan again.

        One route out, `"offer"`, to the `approve` node: the revised plan
        with a new revision and `moved`, or the unchanged plan with a
        `switch_failed`, which the plan card shows on the row the user
        switched (`harness.studio.translate`), so no chat message repeats it.
        """
        pick = node_input.get("switch") if isinstance(node_input, dict) else None
        pick = pick if isinstance(pick, dict) else {}
        plan = readable_plan(ctx, ctx.state.get("plan"))
        assert plan is not None, "approve routes a switch only for a plan it read"
        choice_id, option_id = str(pick.get("choice_id")), str(pick.get("option_id"))
        # The state as it stood, which a switch that fails or is stopped
        # leaves as it found.
        before = restorable_state(ctx)
        try:
            # A `resolve_definition` call this turn already made is served its
            # answer (`harness.pipeline.translation.discovery.resolution.resolving_once`).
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
    """The `approve` payload offering `plan` unchanged after the switch of row
    `choice_id` to option `option_id` failed with `error`: `switch_failed`
    names the row, the option, the code, the sentence saying why and
    whether the same switch can succeed if asked again."""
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
    """`revision`'s payload, unless the user stops the switch first.

    The revision runs while the node holds the turn's `StopScope` open
    (`harness.turn.node.NodeCtx.stop`), so the first Stop sets the scope's
    event and ends the revision, not the turn. The scope closes as soon as
    the revision or the Stop ends the wait, before any cleanup, so a Stop
    the scope took always ends the switch stopped and a later one ends the
    turn. A stopped revision is cancelled and awaited without taking its
    outcome, so a revision that ends in any way once the Stop came, an error
    its cleanup raises included, ends stopped, as does one that finishes in
    the same wait as the Stop. The `switch` node puts the state it wrote
    back, so the plan stands unchanged. A cancellation of the node itself,
    while the revision unwinds, still cancels the node. A pick's replan
    that ended on the planner's question to the user (`{"asked": ...}`,
    `harness.graph.interfaces.PlannerModel`) stays paused though the Stop came in
    the same wait: the question is the user's to answer, so its payload is
    answered and the node pauses on it, offering no plan beside it.

    Raises:
        SwitchFailedError: Under `SWITCH_CANCELLED` when the user stopped
            the switch, else as `revision` raises it.
    """
    running = asyncio.ensure_future(revision)
    stopped: asyncio.Future[Any] | None = None
    finished: set[asyncio.Future[Any]] = set()
    was_stopped = False
    try:
        # The scope closes as the wait returns, before any cleanup awaits, so
        # a Stop either lands while the revision can still be stopped or
        # finds the scope closed and ends the turn.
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
    """Whether `running`, done, answered a question to the user."""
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
    """The `approve` payload of `plan` revised for the switch, `unit` the
    unit a unit row's switch names beside `option_id`, when it names one.

    Raises:
        SwitchFailedError: If the switch cannot be applied, with the note to show.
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
        # A part's prices row stating a whole unit, as for a part Search
        # refused to read in the unit its question chose, offers no switch.
        # A switchable prices row replans with the pick
        # (`harness.agents.host.decision_pick`).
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
    """The label `decision`, a scope decision, gives the option `option_id`, else the id."""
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
    """What one decision of the switched row moves: the pin the planner states for it,
    the reading the switch stores it under, the `/v2` part the switch reads its
    alternatives from, and the block on record for it, `None` for a source held as its
    part alone or read from a reading. `dataset` is the dataset the part describes; a
    source holding no part holds one once route 4 describes `dataset` (`_described`).

    `moved_for` is `None` for a pin's own scope decision, which every requirement
    stating `pin` follows. For an input alignment moved onto a compile
    (`harness.plan.state.plan_slots.AlignedPin`), the decision on an axis it moved is
    that requirement's alone: `moved_for` is its id, and `dataset` and `block` are the
    compile's."""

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
    """What switching `decision`, a decision of `plan`'s switched row, moves (`_EditTarget`).

    A pin's own scope decision (`harness.plan.model.decisions.is_scope_choice`) moves the
    pin it fixes, a windowed copy read as the pin it copies (`to_origin`). Its part is the
    one the pin's source on record holds (`PinSource.answer`, or a block keeping one,
    `on_record`), and its reading the newest of the pin, else the pin read as the
    requirements stating it state it (`_stated_reading`), with the block on record. A
    decision on an axis alignment moved for one requirement (`held`), which only that
    requirement cites, moves that requirement alone, from the compile it is pinned to
    (`harness.plan.state.plan_slots.compiled_pin`); its reading is the newest of the pin
    the alignment record says it states (`AlignedInput.stated_pin`), whose words and roles
    the input keeps.

    Raises:
        SwitchFailedError: If `decision` is neither, nothing on record for its pin holds
            what the switch reads, or the requirements stating the pin read it in
            different words or parties.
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
    """`target` with its `/v2` part: the one it holds, else the route 4 part describing
    `target.dataset` through data-mcp's `resolve_definition`.

    Raises:
        SwitchFailedError: If the describe does not complete, Search refuses it, or its
            answer is not one definite part.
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
    """One source an edit moved: its target, the answer describing the dataset the
    edit stored, that dataset's id, the digest the switch stores for it, and `renamed`,
    the new label of each set the edit gave one, by the label it had."""

    target: _EditTarget
    answer: Mapping[str, Any]
    spec_id: str
    digest: dict[str, Any]
    renamed: Mapping[str, str] = field(default_factory=dict)


async def _edited(
    target: _EditTarget, *, state: SessionState, axis: str, option_id: str, label: str
) -> _Edited:
    """`target` moved to `option_id` on `axis`: the ready edit its part's alternative
    carries, posted as it is to route 5, and the answer describing the dataset it
    stored (`harness.plan.search.dataset_edit.edited_answer`).

    The digest keeps the words of the reading it replaces, records the switched axis as
    `SWITCHED` and every other as the part held it (`settled_after_edit`), and keeps the
    planner's axes less the switched one. Its block keeps the names the switched source's
    parties had (`harness.plan.search.envelope.with_switched_names`), so a requirement
    naming "Africa" names what the option counts as Africa.

    Raises:
        SwitchFailedError: If the part offers no edit to the option, or dfo-apis did
            not apply or describe it.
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
    origin = target.block or own_block(state, target.dataset) or spec_block_view(target.part)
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
    """Give the block of `digest`, the answer describing the dataset a switch moves
    `origin`'s to, the names `origin`'s parties had
    (`harness.plan.search.envelope.with_switched_names`)."""
    for summary in digest.get("part_digests") or ():
        if origin is not None and summary.get("spec_block") is not None:
            summary["spec_block"] = with_switched_names(summary["spec_block"], origin=origin)


def _relabelled(origin: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, str]:
    """The label of each named set `block`, a switched dataset's, states, by the label
    `origin`'s block gives the set on the same role column, where the two differ."""
    before, after = readable_source(origin), readable_source(block)
    if before is None or after is None:
        return {}
    labels = {group.role: group.label for group in after.groups}
    return {
        group.label: label
        for group in before.groups
        if (label := labels.get(group.role)) is not None and label != group.label
    }


def _with_set_names(
    requirement: DatasetRequirement, renamed: Mapping[str, str], *, plan: PlannerPlan
) -> DatasetRequirement:
    """`requirement` with each set it names by the label its earlier source gave it named
    by its switched source's (`renamed`), since the label may count parties the option
    changed ("the 54 countries in Africa"). A name a calculation of `plan` states too
    stays, since both name one set."""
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
    """The dataset the choice ids of `reading` name (`SearchReading.held_choices`), which
    the reading a switch stores from it keeps, so each choice keeps its id: the
    reading's own `choice_base`, else its spec_id."""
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
    """The `approve` payload of `plan` revised for the switch of `targets`' sources to
    `option_id` on `axis`, named `label` where no part lists it.

    A source holding no part is described on route 4 first (`_described`), so every
    target holds a `/v2` part. Each part's alternative for `option_id` carries
    its ready edit, which the switch posts and then describes (`_edited`); the harness
    builds no identity, entry or group. Each requirement pinning a switched source is
    re-pinned to the dataset the edit stored, an axis alignment's input alone where the
    row is its own, and the plan is revised by the planner adapter with no model call
    (`harness.graph.interfaces.PlannerModel.revise`), each switched source held as its
    described part with its stored definition.

    Raises:
        SwitchFailedError: If the switch cannot be applied, with the note to show.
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
    """The card's id for the row of `axis` on the switched dataset `spec_id`, as
    `_moved_row` names it: `plan`'s row for it, else the id such a row would have over
    every switched source, else the axis's own id on the dataset."""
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
    """The `approve` payload of `plan` revised for a switch of its count row
    (`harness.cards.plan_card.display.count_choice_id`) to the count `option_id` names.

    The row states how the pins it stands for are counted
    (`harness.cards.plan_card.display.listed_together`), each pin `decision` or one
    listed with it, a windowed copy read as the pin it copies. The row's
    counts are those every pin offers (`harness.cards.plan_card.display.count_options`),
    and each pin's other count is a dataset Search already named beside it,
    with a definition on record (`_count_spec_ids`), so no edit is posted to
    Search. A count a `/v2` part offers with no block on record of its own
    (`_undescribed`) is
    described on route 4 (`_described_count`), and its block stored with the
    revision (`harness.turn.slots.searches.store_search`), so a later switch of the
    card's unit row reads that count's unit offer. Every requirement stating any of the pins
    (`harness.agents.planner.submit.pins.statement`) is re-pinned to its pin's other count
    (`harness.plan.model.plan.repinned`) in one revision, and the plan is revised with
    no model call, the user's pick of each count held
    (`PlannerModel.revise`'s `picked`), so the measure decision admission
    writes for each new pin is the user's. Nothing else moves.

    Raises:
        SwitchFailedError: If the row offers no count under `option_id`, no
            record names that count's spec_id for one of its pins, a count to
            describe is not described, no requirement states a pin, or the
            revision is refused.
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
    # The minimal planner's program, re-pinned as the revision re-pinned its reads.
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
    """Whether the count a switch moves a pin to, whose block on record is `block`, is
    to be described: the pin's own block `pinned` keeps a `/v2` part
    (`harness.plan.search.answer.ANSWER_ENTRY_KEY`), and `block` is none or keeps an
    entry stating no `status`, the part's `measure` alternative, which lists no unit
    offer."""
    if answered_part(pinned) is None:
        return False
    entry = None if block is None else block.get(ANSWER_ENTRY_KEY)
    return block is None or (isinstance(entry, Mapping) and entry.get("status") is None)


def _reading_of(readings: Sequence[SearchReading], pin: str) -> SearchReading | None:
    """The newest of `readings` reading `pin`, `None` when none does."""
    return next((reading for reading in readings if reading.spec_id == pin), None)


async def _described_count(
    dataset: str,
    *,
    reading: SearchReading | None,
    origin: Mapping[str, Any] | None,
    label: str,
    held: PartRecords | None = None,
) -> dict[str, Any]:
    """The digest of the route 4 answer describing `dataset`, a count a switch moves a
    pin to (`harness.plan.search.dataset_edit.described_answer`), keeping the words and
    choice base of `reading`, the pin's reading, where there is one, and the names of
    `origin`, the pin's block (`_keep_names`).

    Raises:
        SwitchFailedError: If dfo-apis did not describe it.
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
    """The `approve` payload of `plan` revised for a switch of its unit row,
    the decision under `slot` (`harness.pipeline.prices.unit_slot`), to the
    unit picked (`_picked_unit`).

    The plan holds the row: its unit is the one the requirements citing it
    state (`harness.pipeline.prices.plan_unit`), and its series are the
    distinct pins of those requirements as the planner states them
    (`harness.agents.planner.submit.pins.statement`, `harness.turn.slots.units.unit_rows`), which
    already carry any count or scope switch of the card. The row's offer is
    the one the card showed, recomputed from those pins' blocks
    (`harness.turn.slots.units.unit_row_offers`). Each pin is read in the unit
    picked at once (`_reread_pin`), with the series the unit question's
    answer fetched for each part of the row the plan has not absorbed
    (`harness.pipeline.prices.unabsorbed_parts`) where Search reads it
    (`_reread_unread`), each series Search read
    is held as the source of the series it replaces (`_hold_read_sources`),
    and each such part's read is recorded for a later plan to pin
    (`harness.turn.slots.units.record_units_reread`) once the revision lands. Every
    requirement citing the row is re-pinned to its own pin's read
    (`harness.plan.model.plan.repinned`) and states the unit. The plan is revised with
    no model call, the unit picked held for the row (`PlannerModel.revise`'s
    `units`), and admission writes the row again in that unit
    (`harness.pipeline.prices.prices_decisions`). Each pin, each such part
    and each series read for them is decided `user` in the unit picked
    (`harness.turn.slots.units.user_prices`).

    Raises:
        SwitchFailedError: Non-retryable when the plan holds no such row or
            no requirement cites it, the row offers no unit, or the unit
            picked lies outside its offer or is the one it holds; as
            Search's refusal says (`harness.cards.units.switch.UnitRefused`) when
            it cannot read a pin in the unit, or a series of a part
            the plan does not read; and as the revision's refusal when it
            is refused.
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
    # The minimal planner's program, re-pinned as the revision re-pinned its reads.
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
    """Search's read of the series `pin` in `unit`
    (`harness.graph.nodes.orchestrate.reread_in_unit`), `None` when its block
    (`harness.turn.slots.units.pin_block`) is served in `unit` as it stands.

    The series is posted from the newest of `readings` of it, so its words and roles
    stand, else from its block. A pin a count switch moved to another count of a series
    (`harness.turn.slots.units.counted_from`) has no block or reading of its own: its
    block is the `/v2` alternative the series' part offers it as
    (`harness.turn.slots.units.count_block`), a dataset of its own holding any scope
    the series was switched to, read under the series' newest reading.

    Raises:
        SwitchFailedError: Non-retryable when no block on record states `pin`.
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
    """`_reread_pin` for the series a unit question's answer fetched for a
    part of the row the plan does not read: `None` when no block on record
    states it or Search refuses it in `unit` for good. The row offers what
    its pins convert into (`harness.turn.slots.units.unit_row_offers`), so such a
    part cannot hold the switch back; with no read in `unit`, it sits on no
    row (`harness.pipeline.prices.plan_held_choices`). A refusal the same
    switch can escape (`UnitRefused.retryable`) is answered as it stands, so
    the switch fails and can be asked again, and the part is not left off
    the row by a passing fault."""
    if pin_block(cast(SessionState, ctx.state), series) is None:
        return None
    read = await _reread_pin(ctx, series, unit, surface=surface, readings=readings)
    if isinstance(read, UnitRefused):
        return read if read.retryable else None
    return read


async def _hold_read_sources(
    ctx: NodeCtx[GraphEvent], reads: Mapping[str, UnitResubmitted]
) -> None:
    """Hold each series Search read a unit row's pin as (`reads`, by the pin)
    as a pin source (`harness.plan.state.plan_slots.PIN_SOURCES_SLOT`), the pin's source replaced
    by it (`_pin_source`), as a scope switch holds what it compiles.
    Admission and the revision's discovery read the re-pinned requirement's
    dataset from that block (`harness.pipeline.translation.discovery`), so a series Search
    answered for scope entries, which a search for its identity alone does
    not find again, is found. Each block keeps the names of the pin it replaces
    (`_keep_names`), since a read in another unit posts no words."""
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
    """The unit a switch of a unit row offering `offer` picks: `unit` when
    the answer states one, which `option_id` must name
    (`harness.cards.units.offer.unit_option_id`), else the whole unit the row lists
    under `option_id` (`row_units`).

    Raises:
        SwitchFailedError: Non-retryable when `unit` is no unit or not the
            one `option_id` names, `option_id` names no unit the row lists,
            or the unit lies outside `offer` (`offered_unit_refusal`).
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
    """The refusal of a switch to `unit`, which `offer` does not hold, `refusal` saying why
    (`offered_unit_refusal`), or no plan can state."""
    why = f": {refusal}" if refusal is not None else ""
    return SwitchFailedError(
        f"Search does not offer {unit_phrase(unit, offer)} for these figures{why}.",
        code=_OPTION_UNAVAILABLE,
    )


def _unit_not_switchable() -> SwitchFailedError:
    """The refusal of a switch of a whole unit no re-read can move: a row
    under a part's prices slot, or a unit row whose requirements state no
    one unit or pin a series with no block on record
    (`harness.turn.slots.units.unit_row_offers`)."""
    return SwitchFailedError(
        "This plan's unit cannot be changed here. Ask for the unit you want.",
        code=SCOPE_CHOICE_NOT_APPLIED,
    )


def _already_chosen() -> SwitchFailedError:
    """The refusal of a switch to the option its row already holds."""
    return SwitchFailedError("That choice is already on the plan.", code=SCOPE_CHOICE_NOT_APPLIED)


def _count_spec_ids(ctx: NodeCtx[GraphEvent], pin: str) -> dict[str, str]:
    """Each count a pin of `pin` may be counted as, by label, with its spec_id.

    Read from the elected measure (`harness.plan.terms.workflow.ElectedMeasure`) of the
    block on record for `pin` (`harness.plan.state.standing.held_sources`, else this turn's
    or an earlier turn's search): its own label for `pin` and each other
    count with the spec_id Search gave it. A pin that is itself one of those
    other counts may hold no block, as when the planner pinned it from the
    source that offered it; the counts are then read from the block of a
    source that offers `pin`. Empty when no block on record names `pin`'s
    counts.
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
    """The block of each source the planner holds
    (`harness.plan.state.standing.held_sources`), then of each this turn's searches
    returned, by spec_id."""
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
    """The conversation's stored readings, newest first: this turn's, then earlier turns'."""
    readings: list[SearchReading] = []
    for item in reversed(conversation_readings(ctx.state)):
        try:
            readings.append(SearchReading.model_validate(item))
        except ValidationError:
            continue
    return readings


def _choice_gone() -> SwitchFailedError:
    """The refusal of a switch whose row the plan no longer holds."""
    return SwitchFailedError("That choice is no longer on the plan.", code=SCOPE_CHOICE_NOT_APPLIED)


def _record_gone() -> SwitchFailedError:
    """The refusal of a switch with no record of its source's scope to post from."""
    return SwitchFailedError(
        "Search's record of this source is gone.", code=SCOPE_CHOICE_NOT_APPLIED
    )


def _stated_reading(stated: PlannerPlan, *, pin: str) -> SearchReading:
    """`pin`, which no reading names, read as each requirement of `stated` pinning it
    states it: under its measure, naming and holding open the parties a search for
    it would (`harness.pipeline.translation.discovery.search.requirement_parties`).

    A switch re-pins every one of those requirements and stores one reading of
    the switched dataset, so they must agree.

    Raises:
        SwitchFailedError: If no requirement of `stated` pins `pin`, or those
            that do name it in different words or parties.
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


# How a switch's compile fails, by what Search did: the sentence the card
# shows, worded for `{label}`, and whether the same switch can succeed if
# asked again. Search not answering (unreachable, out of time) can;
# Search refusing the option, or answering with no data, repeats.
_COMPILE_FAILURES: dict[str, tuple[str, bool]] = {
    "unanswered": ("Search could not count {label} just now.", True),
    "refused": ("Search cannot count {label} for this source.", False),
    "empty": ("Search holds no data counted as {label} here.", False),
}


def _compile_failed(failure: str, *, label: str, code: str) -> SwitchFailedError:
    """The `SwitchFailedError` for a compile that failed as `failure` (`_COMPILE_FAILURES`)."""
    sentence, retryable = _COMPILE_FAILURES[failure]
    return SwitchFailedError(sentence.format(label=label), code=code, retryable=retryable)


def _pin_source(
    replaced: PinSource | None, digest: Mapping[str, Any], reading: SearchReading
) -> PinSource:
    """The pin source of a switched dataset: the one it replaces, holding the switched block.

    It keeps none of the replaced source's warnings. A card lists rows of a
    pin from a search part that dropped part of the ask only once the
    translator's own search, asking the requirement's roles and years,
    answered with that pin and dropped nothing (`harness.pipeline.translation.discovery`), so
    the dataset the switch edits answers the requirement. The switched dataset is
    the one route 5 stores for that dataset on the option the user picked, which
    posts no text for Search to drop, and the run retrieves the dataset the card
    shows (`harness.pipeline.translation.discovery.pins.narrowed_pin`). A reading of
    it in a later turn carries no warnings either. It holds the definition dfo-apis
    stores for the dataset where the digest read it (`recorded_answer_digest`); the
    digest's currencies are the conversation's to hold once
    (`harness.turn.slots.units.held_currency_offers`).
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
    """Apply a chip: move choice `choice_id` of the conversation's newest
    reading holding it, the reading `spec_id` the chip was offered on, to
    `option_id`, fetch what Search compiles, and return the hand-back the
    agent answers from.

    The reading's dataset is described on route 4 through `surface` (`_described`),
    the ready edit its part's alternative for `option_id` carries is posted to route 5
    (`_edited`), the dataset the edit stores is stored as the plan-card switch stores
    it, and its spec_id is
    fetched with the orchestrator's `fetch` tool once for each way the answer
    fetched the reading, with that fetch's arguments (`FetchReading.args`:
    its places, period and reading of the family), so the chip changes the
    chosen option alone. Its frames, served scope and step reach the turn as
    any fetch's do. Once every fetch returned data, the chip applied is
    recorded under `ORCHESTRATOR_APPLIED_KEY`, with the option it moved from
    and the spec_id Search compiled, and its step succeeds.

    A chip that cannot be applied, because no reading holds the choice or
    the newest one is not `spec_id` (`CHIP_STALE_NOTE`, as the studio refuses
    it), the option is not one Search can serve, or Search refuses or fails
    the describe or the edit, fetches nothing: the hand-back carries the note a plan-card
    switch shows, and the `APPLY_CHOICE_STEP_TOOL` step fails with it under
    the code the switch reports (`SwitchFailedError.code`), to be retried
    after a delay where the same chip can succeed later
    (`SwitchFailedError.retryable`) and otherwise not to be retried. A fetch
    refused fails the chip the same way under the fetch's code (`_fetched`),
    with nothing recorded as applied.

    A count chip (`is_count_choice`) is applied by `_apply_other_count`.

    Returns:
        `{"status", "text"}` for the `orchestrate` node.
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
    """Apply a count chip: read the part the answer read as spec_id
    `spec_id` as `option_id`, one of the other counts its reading offers
    (`harness.cards.records.chips.stored_count`), and return the hand-back the
    agent answers from.

    The other count is a dataset Search already named, with a definition on
    record from the turn that offered it
    (`harness.turn.conversation.state.ConversationState.recorded_identity`), so nothing
    is resubmitted. Its spec_id is fetched with the orchestrator's `fetch`
    tool once for each way the answer fetched the part
    (`FetchReading.args`), and the fetch reads it as the offering reading's
    other count (`SearchReading.sibling_of`). Once every fetch returned
    data, the chip applied is recorded under `ORCHESTRATOR_APPLIED_KEY`, with
    the count it moved from and the spec_id it moved to.

    A chip whose part reads a count other than `spec_id` (`CHIP_STALE_NOTE`), or
    whose option is not one of the other counts offered, fetches nothing and
    fails its step, as `apply_stored_choice` fails a scope chip. A fetch
    refused fails it the same way under the fetch's code (`_fetched`).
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


# The codes of a fetch refusal that can pass if the same fetch is made later:
# `fetch` words these "Fetch it again" and states no retry mode of its own.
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
    """The results of fetching `spec_id` with the orchestrator's `fetch` tool
    once for each way the answer fetched `reading` (`FetchReading.args`),
    one after another, as the agent's own calls run.

    Raises:
        SwitchFailedError: At the first fetch refused (a result stating a
            `code`), under that code, retryable when the refusal's retry
            mode or its code says the same fetch can pass later. A fetch
            that raised (`HarnessCode.RAISED`) carries its answer
            (`SwitchFailedError.answer`). Later fetches are not made.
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
    """Fail the `APPLY_CHOICE_STEP_TOOL` step of a chip that cannot be applied
    with `error`, and return the hand-back telling the agent so, followed by
    the answer of a fetch that raised (`SwitchFailedError.answer`)."""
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
    """Record the `APPLY_CHOICE_STEP_TOOL` step, when the executor records steps."""
    if record_step is not None:
        record_step(
            tool=APPLY_CHOICE_STEP_TOOL,
            args=dict(args),
            result=result,
            step_id=APPLY_CHOICE_STEP_TOOL,
        )
