"""The turn's searches, the conversation's readings and the stored plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from harness.cards.records.text import Origin, SearchReading
from harness.cards.units.offer import served_base_years, served_unit
from harness.cards.units.prices import open_prices
from harness.pipeline.contracts import (
    reading_facts,
)
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import stored_plan
from harness.plan.search.part_reads import block_years_beside, measure_offers, served_measure
from harness.plan.state.plan_slots import scope_unread
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import with_blocks
from harness.turn.slots.keys import (
    ORCHESTRATOR_DEFINITIONS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT,
    ORCHESTRATOR_SPEC_WARNINGS_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.units import held_currency_offers, hold_currencies, unit_settled
from harness.wire.units import UnitPrices

if TYPE_CHECKING:
    from harness.turn.node import NodeCtx


def store_search(
    state: SessionState,
    digest: Mapping[str, Any],
    *,
    asked: Sequence[Sequence[str]] = (),
    held_open: Sequence[Sequence[str]] = (),
    origin: Origin = "search",
) -> list[dict[str, Any]]:
    """Store what a search read, and return its parts as the model reads them, without their blocks.

    A part's block and warnings are kept against a later part that offers the same spec_id as a
    candidate, since a pin of it is one of the search that settled on it. Otherwise `with_blocks`
    decides, and keeps the scope content of an earlier block that says more.

    `asked` and `held_open` are each part's flow parties, by position.
    """
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    spec_warnings = dict(ORCHESTRATOR_SPEC_WARNINGS_SLOT.read(state))
    searches = list(ORCHESTRATOR_SEARCHES_SLOT.read(state))
    own = {stored["spec_id"] for stored in searches if stored.get("spec_id")}
    skill_ids = [skill["id"] for skill in digest.get("skills") or []]
    observed_at = datetime.now(UTC)
    readings = []
    found: dict[str, Mapping[str, Any]] = {}
    if definitions := digest.get("definitions"):
        ORCHESTRATOR_DEFINITIONS_SLOT.write(
            state, {**ORCHESTRATOR_DEFINITIONS_SLOT.read(state), **definitions}
        )
    hold_currencies(state, digest.get("currencies"))
    currencies = held_currency_offers(state)
    for index, part in enumerate(digest.get("part_digests") or []):
        reading = {
            key: value
            for key, value in part.items()
            if key not in ("spec_block", "candidate_blocks")
        }
        blocks = {
            spec_id: scope_unread(block)
            for spec_id, block in (part.get("candidate_blocks") or {}).items()
            if spec_id not in own
        }
        facts: dict[str, Any] = {}
        if part.get("spec_block") and part.get("spec_id"):
            blocks[part["spec_id"]] = part["spec_block"]
            own.add(part["spec_id"])
            facts = reading_facts(
                part["spec_block"], definition=(definitions or {}).get(part["spec_id"])
            )
            if beside := block_years_beside(
                part["spec_block"], definition=(definitions or {}).get(part["spec_id"])
            ):
                reading["years_beside"] = beside
            if part["spec_id"] not in unit_settled(state) and (
                prices := open_prices(
                    part["spec_block"], window=part.get("window"), currencies=currencies
                )
            ):
                reading["open_prices"] = prices
            unit = served_unit(part["spec_block"])
            if ("open_prices" in reading or (unit and unit.prices is UnitPrices.CONSTANT)) and (
                base_years := served_base_years(part["spec_block"], currencies=currencies)
            ):
                reading["constant_prices"] = base_years
        if mentions := reading.get("resolved_sources"):
            blocks = {
                spec_id: {**block, "_resolved_sources": mentions}
                for spec_id, block in blocks.items()
            }
        found = with_blocks(found, blocks)
        if asked:
            facts["asked_roles"] = list(asked[index])
        if held_open:
            facts["open_roles"] = list(held_open[index])
        stored = SearchReading.from_part(
            {**reading, **facts}, skills=skill_ids, origin=origin, observed_at=observed_at
        )
        for spec_id in blocks:
            spec_warnings[spec_id] = [
                w.model_dump(mode="json") for w in stored.warnings_of(spec_id)
            ]
        searches.append(stored.model_dump(mode="json"))
        readings.append(reading)
    ORCHESTRATOR_SPECS_SLOT.write(state, with_blocks(specs, found))
    ORCHESTRATOR_SPEC_WARNINGS_SLOT.write(state, spec_warnings)
    ORCHESTRATOR_SEARCHES_SLOT.write(state, searches)
    if described := {
        skill["id"]: skill["description"]
        for skill in digest.get("skills") or []
        if skill.get("description")
    }:
        ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT.write(
            state,
            {
                **dict(ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT.read(state)),
                **described,
            },
        )
    return readings


def conversation_readings(state: SessionState) -> list[dict[str, Any]]:
    """The conversation's stored search readings, oldest first."""
    return [
        *ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("readings", []),
        *ORCHESTRATOR_SEARCHES_SLOT.read(state),
    ]


# What the plan card opens with when the plan the user had was stored in a shape `Plan` rejects.
UNREADABLE_PLAN_NOTE = (
    "The plan you were shown could not be read after an update, so this is a new plan for "
    "the same question, with any change you typed."
)

# What the card opens with when the answered plan divided by a total worked out before an update.
STALE_WHOLE_NOTE = (
    "The plan you were shown divided by a total worked out before an update, so this plan "
    "asks for that total again, with any change you typed."
)


# The same when the planner drafted no plan in its place. The planner's refusal follows it.
UNREADABLE_PLAN_UNPLANNED_NOTE = (
    "The plan you were shown could not be read after an update, and the question could not "
    "be planned again."
)

# The same for a stale whole, when the planner drafted no plan in its place.
STALE_WHOLE_UNPLANNED_NOTE = (
    "The plan you were shown divided by a total worked out before an update, and the "
    "question could not be planned again."
)


def readable_plan(ctx: NodeCtx[Any], raw: str | None) -> PlannerPlan | None:
    """The plan `raw` has, or `None`. A plan stored in a shape `Plan` rejects is none, and the slot
    is cleared here, so that no later node reads it again.
    """
    plan = stored_plan(raw, state_key="plan")
    if raw and plan is None:
        ctx.state["plan"] = None
    return plan


@dataclass(frozen=True)
class Offer:
    """One reading a search block offers, on axis "what" for the block's, else on the axis it
    differs on.
    """

    block: str
    axis: str
    label: str | None


def offers(specs: Mapping[str, Any]) -> dict[str, Offer]:
    """Each spec_id the turn's search blocks offer, by the first block to offer it. A search's block
    comes before that of a later `fetch`, so a sibling reads as the search offered it.
    """
    offered: dict[str, Offer] = {}
    for spec_id, block in specs.items():
        offered.setdefault(spec_id, Offer(block=spec_id, axis="what", label=served_measure(block)))
        for alternative in measure_offers(block):
            offered.setdefault(
                alternative.spec_id,
                Offer(block=spec_id, axis=alternative.axis, label=alternative.label),
            )
    return offered
