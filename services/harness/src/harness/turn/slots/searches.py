"""Turn search slots: `store_search`, the conversation readings, the stored plan and `counts_chosen`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from harness.cards.records.text import Origin, SearchReading
from harness.cards.units.prices import open_prices
from harness.pipeline.contracts import (
    reading_facts,
)
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import stored_plan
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
    """Store what a `resolver_digest` read in the orchestrator's session state,
    and return its parts as the model reads them, without their blocks.

    Each part's spec blocks, its own and its candidates', go under
    `ORCHESTRATOR_SPECS_KEY`, each candidate's marked as one whose scope
    choices Search has not stated (`harness.plan.state.plan_slots.scope_unread`),
    and the part's warnings under `ORCHESTRATOR_SPEC_WARNINGS_KEY`, where
    `fetch` finds them. The description of each skill the digest names goes
    under `ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY`, by skill id. The part holds
    each of its spec_ids with its own record and warnings. An earlier block
    of the spec_id, of an earlier part or already stored, that says more about
    its scope choices keeps its scope content standing
    (`harness.plan.state.standing.with_blocks`). The parts' blocks are merged
    first and joined to the store once, which copies it once. The definitions and
    currencies dfo-apis stores for the parts' datasets, which the digest holds where its
    reader read them (`harness.pipeline.answer_digest.answer_digest`), go under
    `ORCHESTRATOR_DEFINITIONS_KEY` and, for each dataset the conversation holds none
    for, `ORCHESTRATOR_CURRENCIES_KEY` (`hold_currencies`), by dataset id: the
    conversation's one copy of each dataset's currencies, which no block holds. Each part joins
    `ORCHESTRATOR_SEARCHES_KEY` as a `SearchReading` from `origin`. `asked`
    holds each part's asked flow parties by position, and `held_open` those it
    asked to hold open. Each is empty when no part's are known. A `definite`
    part whose prices are open over several years reads with `open_prices` (`harness.cards.units.prices.open_prices`), which tells the
    model to ask its unit.

    A spec_id a part holds as its own keeps that part's block and warnings
    against a later part offering it as a candidate, since a pin of it is
    one of the search that settled on it (`harness.agents.host.answers`, which
    reads both for the pin). Between blocks no search settled, or two
    searches that each settled it, `with_blocks` decides.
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
            facts = reading_facts(part["spec_block"])
            if part["spec_id"] not in unit_settled(state) and (
                prices := open_prices(
                    part["spec_block"],
                    window=part.get("window"),
                    other_prices=part.get("other_prices") or (),
                    currencies=currencies,
                )
            ):
                reading["open_prices"] = prices
        if mentions := reading.get("resolved_sources"):
            blocks = {
                spec_id: {**block, "_resolved_sources": mentions}
                for spec_id, block in blocks.items()
            }
        found = with_blocks(found, blocks)
        spec_warnings.update(dict.fromkeys(blocks, reading.get("warnings") or []))
        if asked:
            facts["asked_roles"] = list(asked[index])
        if held_open:
            facts["open_roles"] = list(held_open[index])
        stored = SearchReading.from_part(
            {**reading, **facts}, skills=skill_ids, origin=origin, observed_at=observed_at
        )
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
    """The conversation's stored search readings as JSON, oldest first: the
    earlier turns' (`ORCHESTRATOR_PRIOR_LEDGER_KEY`), then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`)."""
    return [
        *ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("readings", []),
        *ORCHESTRATOR_SEARCHES_SLOT.read(state),
    ]


# What the plan card opens with when the plan the user held was stored in a
# shape `harness.plan.model.plan.Plan` rejects, and the question was planned
# again.
UNREADABLE_PLAN_NOTE = (
    "The plan you were shown could not be read after an update, so this is a new plan for "
    "the same question, with any change you typed."
)

# What the card of a plan drafted again opens with when the plan the user answered
# divided by a total worked out before an update (`harness.plan.state.held_plan.rests_on_stale_whole`).
STALE_WHOLE_NOTE = (
    "The plan you were shown divided by a total worked out before an update, so this plan "
    "asks for that total again, with any change you typed."
)


# What the closing text opens with when the plan the user held was stored in
# a shape `harness.plan.model.plan.Plan` rejects, and the planner drafted no
# plan in its place. The planner's own refusal follows it.
UNREADABLE_PLAN_UNPLANNED_NOTE = (
    "The plan you were shown could not be read after an update, and the question could not "
    "be planned again."
)

# What the closing text opens with when `approve` dropped the plan the user held
# for resting on a stale whole (`STALE_WHOLE_NOTE`), and the planner drafted no
# plan in its place.
STALE_WHOLE_UNPLANNED_NOTE = (
    "The plan you were shown divided by a total worked out before an update, and the "
    "question could not be planned again."
)


def readable_plan(ctx: NodeCtx[Any], raw: str | None) -> PlannerPlan | None:
    """The plan `raw` holds, `ctx.state["plan"]` as a node read it; `None` when it holds none.

    A plan stored in a shape `harness.plan.model.plan.Plan` rejects is none
    (`harness.plan.model.plan.stored_plan`), and the slot is cleared here, by the node
    reading it, so no later node reads it again. `planner` then drafts the
    question from the start: its own entry, or `approve`'s and `execute`'s
    `{"unreadable_plan": True}` output, says so.
    """
    plan = stored_plan(raw, state_key="plan")
    if raw and plan is None:
        ctx.state["plan"] = None
    return plan


# The measure axis that holds a reading's price basis.
PRICE_AXIS = "measurementQualifier"


@dataclass(frozen=True)
class _Offer:
    """One reading a search block offers: the block's own, a count on axis
    "what" with the block's measure, or one of its `alternative_measures`."""

    block: str
    axis: str
    label: str | None
    values: dict[str, Any]


def offers(specs: Mapping[str, Any]) -> dict[str, _Offer]:
    """Each spec_id the turn's search blocks offer, by the first block in
    stored order to offer it. A search's block precedes the block a later
    `fetch` of one of its siblings stores, so a sibling reads as the
    search offered it."""
    offers: dict[str, _Offer] = {}
    for spec_id, block in specs.items():
        resolved = (block or {}).get("resolved") or {}
        offers.setdefault(
            spec_id,
            _Offer(
                block=spec_id,
                axis="what",
                label=resolved.get("measure_label"),
                values=_axis_values(resolved),
            ),
        )
        for alternative in resolved.get("alternative_measures") or ():
            if offered := (alternative.get("definition") or {}).get("spec_id"):
                offers.setdefault(
                    offered,
                    _Offer(
                        block=spec_id,
                        axis=alternative.get("axis") or "",
                        label=alternative.get("label"),
                        values=_axis_values(alternative),
                    ),
                )
    return offers


def block_picks(picked: Sequence[str], offers: Mapping[str, _Offer]) -> dict[str, dict[str, str]]:
    """`picked` by the block that offered each, then by axis ("what" for a
    count, the block's own reading included, "unit" for other prices), each
    axis holding its first pick in `picked` order."""
    by_block: dict[str, dict[str, str]] = {}
    for spec_id in picked:
        if (offer := offers.get(spec_id)) is not None:
            by_block.setdefault(offer.block, {}).setdefault(offer.axis, spec_id)
    return by_block


def paired(picks: Mapping[str, str], offers: Mapping[str, _Offer]) -> tuple[str, str | None]:
    """The reading a count pick and a prices pick of one block name together,
    in words, and the spec_id of the block's offer measuring exactly that,
    None when the block lists none. `picks` holds both axes."""
    count, prices = offers[picks["what"]], offers[picks["unit"]]
    reading = f"{count.label or picks['what']} in {prices.label or picks['unit']}"
    basis = prices.values.get(PRICE_AXIS)
    if not (count.values and basis):
        return reading, None
    wanted = {**count.values, PRICE_AXIS: basis}
    listed = next(
        (
            spec_id
            for spec_id, offer in offers.items()
            if offer.block == prices.block and offer.values == wanted
        ),
        None,
    )
    return reading, listed


def counts_chosen(picked: Sequence[str], specs: Mapping[str, Any]) -> frozenset[str]:
    """The spec_ids whose count the user chose with `picked`, one pause's
    picks in question order, read against the turn's search blocks
    (`ORCHESTRATOR_SPECS_KEY`) as `measure_pair_reply` reads them.

    A pick of other prices alone leaves the count to search: it counts only
    beside a pick of the reading that offered it. A count picked with other
    prices of the same block adds the listed reading measuring both, the
    one the agent is told to fetch. Every other pick counts as it stands."""
    offered = offers(specs)
    chosen = set(picked)
    for block, picks in block_picks(picked, offered).items():
        prices = picks.get("unit")
        if prices is None:
            continue
        if "what" not in picks:
            chosen.discard(prices)
            continue
        if picks["what"] != block:
            chosen.discard(prices)
        if (listed := paired(picks, offered)[1]) is not None:
            chosen.add(listed)
    return frozenset(chosen)


def _axis_values(reading: Mapping[str, Any]) -> dict[str, Any]:
    """What `reading` measures, as each `measure_axis_values` axis's ref."""
    return {
        value["axis"]: (value.get("value") or {}).get("ref")
        for value in reading.get("measure_axis_values") or ()
        if isinstance(value, Mapping) and value.get("axis")
    }
