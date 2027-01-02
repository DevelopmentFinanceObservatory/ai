"""Card switches of a plan's decisions: whether the card offers one, and how the
server applies it, answered by one computation.

`switch_context(state, plan)` reads, once per plan, what every switch of the plan
needs: the plan as the planner states it
(`harness.agents.planner.submit.pins.statement`), the program the minimal planner
stored beside it (`harness.agents.planner.draft.program.load_program`), the turn's
readings, the program's lowering and the site of each slot it writes
(`harness.agents.planner.draft.lower_ops.Site`), with each part's prices
(`harness.agents.planner.draft.program.prices_sites`).
`switch_outcome(context, pick)` answers one pick, writing nothing:

- `Applied`: the server applies it, with the revision of the plan on the card as
  `PlannerAdapter.revise` takes it, the edited program, and whether a refusal of that
  revision by admission may go to a redraft (`may_redraft`);
- `Redraft`: a part's prices the server cannot state, which the planner drafts with
  the pick held, on a plan whose redraft keeps the user's picks;
- `Refused`: neither, with why.

On a plan with a stored program the pick edits the program by its slot's site
(`harness.agents.planner.draft.program.edited`), and the revision is the whole
difference between the program's lowering before and after the edit
(`proposal_patch`). The outcome mirrors admission's pick rules
(`harness.agents.planner.submit.chain._outside_pick`, `_picked_decision`), so a
revision the card offers is one admission holds to the pick. On a plan with no
stored program, written through `propose_plan`, a pick is restated off the card
(`picked_revision`); a pick it cannot restate is refused, since a redraft holds no
decision lowering does not write.

The card offers a planner decision's row only where every option the user has not
chosen comes out `Applied` or `Redraft` (`offered_slots`), and the minimal planner's
entry applies the outcome for the option picked
(`harness.agents.host.adapter.PlannerAdapter._prepare`).
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, TypedDict, cast

from pydantic import ValidationError

from harness.agents.host.events import GraphEvent
from harness.agents.planner.call import Step, prices_switched
from harness.agents.planner.draft.lower import Lowered, lowered
from harness.agents.planner.draft.lower_ops import Site
from harness.agents.planner.draft.model import (
    PICKED_FIXES,
    Draft,
    DraftError,
    InexpressibleError,
    Picked,
    Readings,
    note_step,
    session_steps,
    user_units,
)
from harness.agents.planner.draft.program import edited, load_program, prices_sites
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import statement
from harness.cards.plan_card.display import (
    DECISION_CHOICE_PREFIX,
    decision_option_id,
    offerable_kind,
)
from harness.cards.plan_card.steps import shown_plan
from harness.pipeline.prices import PRICES_BY_LABEL, PRICES_SLOT_PREFIX
from harness.pipeline.translation.discovery.deadline import (
    RESOLVED_AT_STATE_PREFIX,
    RESOLVED_STATE_PREFIX,
)
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import ResolvedBy, is_code_written
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import without_stated_coverage, without_whole_sums
from harness.plan.state.held_plan import save_decision_pick
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    WINDOWED_PINS_SLOT,
    windowed_origins,
)
from harness.plan.state.slot import SessionState
from harness.turn.node import NodeCtx
from harness.turn.slots.keys import (
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_REREAD_KEY,
    ORCHESTRATOR_UNIT_SETTLED_KEY,
)

logger = logging.getLogger(__name__)


class Revision(TypedDict, total=False):
    """The arguments of `PlannerAdapter.revise` a card switch the server applies sets
    beside the plan on the card, as `proposal_patch` and `picked_revision` state them:
    each requirement and decision changed or added, those removed, each answered ask
    the edit accounts for otherwise, the answer mode where it moves, and whether the
    revision holds the pick (`hold_pick`)."""

    evidence_requirements: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    removed_evidence_requirements: list[str]
    removed_decisions: list[str]
    answered: list[dict[str, Any]]
    answer_mode: AnswerMode
    hold_pick: bool


@dataclass(frozen=True)
class Applied:
    """A pick the server applies: `revision`, `PlannerAdapter.revise`'s arguments for
    the plan on the card; `program`, the edited program to store against the revised
    plan, `None` on a plan with no stored program; and `may_redraft`, whether a
    refusal of that revision by admission short of final goes to the planner, which
    holds only where a redraft keeps every pick of the user's."""

    revision: Revision
    program: Draft | None
    may_redraft: bool


@dataclass(frozen=True)
class Redraft:
    """A part's prices the server cannot state, which the planner drafts with the
    pick held (`pick_change`)."""


@dataclass(frozen=True)
class Refused:
    """A pick neither the server nor a redraft applies, with why."""

    why: str


type Outcome = Applied | Redraft | Refused


@dataclass(frozen=True)
class SwitchContext:
    """What every switch of `plan` reads, built once (`switch_context`): the turn's
    `state`, the plan as the planner states it, the stored `program` with its
    `readings`, its lowering (`before`) and the site of each slot (`sites`), each
    `None` or empty for a plan with no stored program."""

    state: Mapping[str, Any]
    plan: Plan
    stated: Plan
    program: Draft | None = None
    readings: Readings | None = None
    before: Lowered | None = None
    sites: Mapping[str, Site] = dataclasses.field(default_factory=dict)


def _codes(refused: DraftError) -> str:
    return ", ".join(problem.code for problem in refused.problems)


def switch_context(state: Mapping[str, Any], plan: Plan) -> SwitchContext:
    """What every switch of `plan` reads in `state` (`SwitchContext`). A stored
    program that lowers to no plan, as one written in a form drafts no longer take, is
    logged, and the plan is read as the program it projects to (`program_of`), or as one
    with none where it projects to none."""
    session = cast(SessionState, state)
    stated = statement(
        plan, to_origin=windowed_origins(session), alignments=ALIGNMENTS_SLOT.read(session)
    )
    program = load_program(state, plan)
    if program is None:
        return SwitchContext(state, plan, stated)
    readings = Readings.from_state(state, plan=plan)
    try:
        before = lowered(program, readings)
    except DraftError as exc:
        # The codes alone: the error's words quote the stored program.
        logger.error("plan %s: its stored program lowers to no plan: %s", plan.version, _codes(exc))
        try:
            program = program_of(plan, state)
            before = lowered(program, readings)
        except (DraftError, InexpressibleError):
            return SwitchContext(state, plan, stated)
    sites = {**before.sites, **prices_sites(plan, program)}
    return SwitchContext(state, plan, stated, program, readings, before, sites)


def switch_outcome(context: SwitchContext, pick: DecisionPick) -> Outcome:
    """How the server meets `pick` on `context`'s plan (the module docstring)."""
    if context.program is None:
        return _outcome_without_program(context, pick)
    site = context.sites.get(pick.slot)
    program = edited(context.program, site, pick.chosen) if site is not None else None
    if site is None or program is None:
        return Refused("the program holds no edit of the row to that option")
    after = _lowered_after(context, pick, program, prices=site.edit == "prices")
    assert context.before is not None
    patch = (
        after
        if isinstance(after, Refused)
        else proposal_patch(context.before.proposal, after, context.stated)
    )
    if isinstance(patch, Refused) or isinstance(after, Refused):
        return patch if isinstance(patch, Refused) else Refused("the edit lowers to no plan")
    if site.edit == "prices":
        if not patch["evidence_requirements"]:
            return Redraft()
        return Applied({**patch, "decisions": [], "hold_pick": True}, program, may_redraft=True)
    # Admission holds the revision to the pick where the picked slot stays; one
    # taking the slot out is the pick itself, held to nothing.
    held = any(d["slot"] == pick.slot for d in after.decisions)
    refused = _pick_rules(pick, patch, after) if held else None
    return refused or Applied({**patch, "hold_pick": held}, program, may_redraft=False)


def _lowered_after(
    context: SwitchContext, pick: DecisionPick, program: Draft, *, prices: bool
) -> Proposal | Refused:
    """`program`, edited for `pick`, lowered on `context`'s readings, a part's prices
    on a copy of the state holding the switch (`_switched_view`)."""
    readings = context.readings
    assert readings is not None
    if prices:
        units = user_units(_switched_view(context.state, pick), context.plan)
        readings = dataclasses.replace(readings, units=units)
    try:
        after = lowered(program, readings).proposal
    except DraftError as exc:
        return Refused(f"the edited program lowers to no plan: {_codes(exc)}")
    # A plan admission records validates (`harness.plan.model.plan.Plan`); an edit
    # whose requirements fail a check the program's own passes is refused here, as
    # admission refuses it (`invalid_plan`).
    assert context.before is not None
    faults = _plan_faults(list(after.evidence_requirements))
    if added := faults - _plan_faults(list(context.before.proposal.evidence_requirements)):
        return Refused(f"the edited program lowers to an invalid plan: {sorted(added)[0]}")
    return after


def _plan_faults(requirements: list[Mapping[str, Any]]) -> frozenset[str]:
    """The checks `requirements` fail as a plan's (`harness.plan.model.plan.Plan`), by message;
    decisions are left out, since admission settles what they fix."""
    try:
        Plan.model_validate(
            {
                "question": "q",
                "status": "pending_approval",
                "evidence_requirements": [
                    {k: v for k, v in r.items() if k != "decision_ids"} for r in requirements
                ],
            }
        )
    except ValidationError as exc:
        return frozenset(str(error["msg"]) for error in exc.errors(include_url=False))
    return frozenset()


def offered_slots(state: Mapping[str, Any], plan: Plan) -> frozenset[str]:
    """The planner decisions of `plan` the card offers as a switch: each of a kind the
    card switches (`harness.cards.plan_card.display.offerable_kind`) whose every option the user
    has not chosen comes out `Applied` or `Redraft`. A computation that raises hides
    the row, logged as an error."""
    try:
        context = switch_context(state, plan)
    except Exception:
        logger.exception("plan %s: no card switch read", plan.version)
        return frozenset()
    offered: set[str] = set()
    stated = {d.slot for d in context.stated.decisions}
    for decision in plan.decisions:
        # A decision fixing nothing is a switch only where the program edits it.
        sited = decision.slot in context.sites
        if (
            not offerable_kind(decision)
            or decision.slot not in stated
            or (decision.fixes is None and not sited)
        ):
            continue
        try:
            outcomes = [
                switch_outcome(
                    context,
                    DecisionPick.on_card(
                        context.stated,
                        slot=decision.slot,
                        chosen=option,
                        sited=sited,
                    ),
                )
                for option in decision.options
                if option != decision.chosen
            ]
        except Exception:
            logger.exception("plan %s: the row %s reads no switch", plan.version, decision.slot)
            continue
        if outcomes and not any(isinstance(outcome, Refused) for outcome in outcomes):
            offered.add(decision.slot)
    return frozenset(offered)


def proposal_patch(before: Proposal, after: Proposal, stated: Plan) -> Revision | Refused:
    """The revision of the plan `before` lowers to that makes it the plan `after`
    lowers to, as `PlannerAdapter.revise`'s arguments: each requirement `after`
    changes or adds, each decision likewise, the requirements and decisions it
    removes, each answered ask it accounts for otherwise, and its answer mode where
    that moves. A dataset requirement is `stated`'s own with the lowered fields laid
    over it, keeping the decisions admission wrote that it cites. A card switch
    changes no decline and removes no ask: a patch that would is `Refused`."""
    if list(before.declined) != list(after.declined) or list(before.removed_asks) != list(
        after.removed_asks
    ):
        return Refused("the edit changes the plan's declines or removed asks")
    old = {r["id"]: r for r in before.evidence_requirements}
    new = {r["id"]: r for r in after.evidence_requirements}
    old_decisions = {d["slot"]: d for d in before.decisions}
    new_decisions = {d["slot"]: d for d in after.decisions}
    answered_before = {a["ask"]: a for a in before.answered}
    on_card = {r.id: r for r in stated.evidence_requirements}
    patch: Revision = {
        "evidence_requirements": [
            _on_card(dict(r), on_card.get(rid)) for rid, r in new.items() if old.get(rid) != r
        ],
        "decisions": [dict(d) for slot, d in new_decisions.items() if old_decisions.get(slot) != d],
        "removed_evidence_requirements": [rid for rid in old if rid not in new],
        "removed_decisions": [slot for slot in old_decisions if slot not in new_decisions],
        "answered": [dict(a) for a in after.answered if answered_before.get(a["ask"]) != a],
    }
    if after.answer_mode != before.answer_mode and after.answer_mode is not None:
        patch["answer_mode"] = AnswerMode(after.answer_mode)
    return patch


def _on_card(lowered_requirement: dict[str, Any], card: Any) -> dict[str, Any]:
    """`lowered_requirement` as the card states it: for a dataset requirement the card
    holds, the card's own with the lowered fields laid over it, citing the decisions
    admission wrote beside the lowered ones."""
    if lowered_requirement.get("kind") != "dataset" or card is None:
        return lowered_requirement
    written = [slot for slot in card.decision_ids if slot.startswith(_CODE_WRITTEN_PREFIXES)]
    cited = list(dict.fromkeys([*(lowered_requirement.get("decision_ids") or ()), *written]))
    return {
        **card.model_dump(mode="json", exclude_none=True),
        **lowered_requirement,
        "decision_ids": cited,
    }


# The slots of the decisions admission writes on a read, which a lowered read leaves
# out: a part's prices, a unit row, a source's measure and its scope choices.
_CODE_WRITTEN_PREFIXES = ("user_prices_", "user_unit_", "source_", "scope_")


def _pick_rules(pick: DecisionPick, patch: Mapping[str, Any], after: Proposal) -> Refused | None:
    """The refusal admission gives a revision of `patch` holding `pick`
    (`harness.agents.planner.submit.chain._outside_pick`, `_picked_decision`), `None`
    where it holds:
    no requirement or decision the card kept may change or go, and the picked slot,
    where it stays, states the picked option."""
    touched = {r["id"] for r in patch["evidence_requirements"]} | set(
        patch["removed_evidence_requirements"]
    )
    if kept := sorted(touched & set(pick.kept_requirements)):
        return Refused(f"the edit changes requirements the card keeps: {kept}")
    slots = {d["slot"] for d in patch["decisions"]} | set(patch["removed_decisions"])
    if kept := sorted(slots & set(pick.kept_decisions)):
        return Refused(f"the edit changes decisions the card keeps: {kept}")
    stays = next((d for d in after.decisions if d["slot"] == pick.slot), None)
    if stays is not None and str(stays["chosen"]) != pick.chosen:
        return Refused("the edited program states another option for the row")
    return None


def _switched_view(state: Mapping[str, Any], pick: DecisionPick) -> dict[str, Any]:
    """A copy of `state` holding the switch of `pick`'s row as the entry notes it
    (`note_switch`, `save_decision_pick`), which `state` itself does not hold."""
    view: dict[str, Any] = dict(state)
    note_switch(view, pick, resuming=False)
    save_decision_pick(cast(SessionState, view), pick)
    return view


def _outcome_without_program(context: SwitchContext, pick: DecisionPick) -> Outcome:
    """`switch_outcome` on a plan with no stored program: a pick `picked_revision`
    restates is applied; a part's prices it cannot restate go to a redraft where the
    plan projects to a program (`program_of`), which keeps the user's picks; any other
    pick is refused. A refusal of a prices revision may go to a redraft only where the
    plan projects."""
    revision = picked_revision(context.stated, pick)
    price = priced(pick)
    if revision is None and not price:
        return Refused("the row's option restates no field a draft carries")
    projects = price and program(context.plan, context.state) is not None
    if revision is None:
        return Redraft() if projects else Refused("the plan projects to no program")
    requirements, decision = revision
    stated = {
        r.id: r.model_dump(mode="json", exclude_none=True)
        for r in context.stated.evidence_requirements
    }
    revised = {**stated, **{str(r["id"]): r for r in requirements}}
    # A part's prices admission states itself, moving a pin where the prices need it;
    # any other field is checked as the plan admission records will be.
    added = (
        frozenset()
        if price
        else _plan_faults(list(revised.values())) - _plan_faults(list(stated.values()))
    )
    if added:
        return Refused(f"the revision makes an invalid plan: {sorted(added)[0]}")
    return Applied(
        {
            "evidence_requirements": requirements,
            "decisions": [] if price else [decision],
            "hold_pick": True,
        },
        None,
        may_redraft=projects,
    )


_PRICES = "prices"


def _as_picked(name: str, chosen: str) -> Any:
    """`chosen`, a card option, as the value of pick `name` of
    `harness.agents.planner.draft.model.Picked`, which refuses an option the pick
    cannot hold."""
    return getattr(Picked.model_validate({name: chosen}), name)


# The requirement fields a card pick sets by the option's own words, each with how an
# option reads as its value: each field a pick a draft carries fixes
# (`harness.agents.planner.draft.model.PICKED_FIXES`), read as
# `harness.agents.planner.draft.model.Picked` reads it, so a plan the server revises
# projects with the pick on its step (`program_of`); and a part's prices (`DecisionFixes.prices`),
# set on each citing requirement's unit, which admission writes and a program leaves out. A pick of
# any other field is refused.
_PICKED_FIELDS: Mapping[str, Callable[[str], Any]] = {
    **{fixed: partial(_as_picked, name) for name, fixed in PICKED_FIXES.items()},
    _PRICES: PRICES_BY_LABEL.__getitem__,
}


# The fields of a `harness.plan.model.decisions.DecisionDraft` a card pick restates of the decision.
_DRAFT_FIELDS = ("slot", "description", "options", "rationale")


def picked_revision(
    stated: Plan, pick: DecisionPick
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """The requirements and the decision a card `pick` restates of `stated`, the plan
    as the planner states it (`harness.agents.planner.submit.pins.statement`), or
    `None` where the server cannot apply it by the option's words alone.

    The decision under `pick.slot` must fix one field of `_PICKED_FIELDS`, whose value
    the picked option names. Each requirement citing it takes that value, the prices
    on its unit for a decision fixing prices, and the decision the option, resolved by
    the user.
    """
    decision = next((d for d in stated.decisions if d.slot == pick.slot), None)
    picked = _picked_field(decision, pick)
    citing = [r for r in stated.evidence_requirements if pick.slot in r.decision_ids]
    if decision is None or picked is None or not citing:
        return None
    name, value = picked
    requirements = [_with_field(requirement, name, value) for requirement in citing]
    if any(requirement is None for requirement in requirements):
        return None
    drafted = decision.model_dump(mode="json", include=set(_DRAFT_FIELDS))
    return cast(list[dict[str, Any]], requirements), {
        **drafted,
        "chosen": pick.chosen,
        "resolved_by": "user",
        "fixes": [name],
    }


def _picked_field(decision: Any, pick: DecisionPick) -> tuple[str, Any] | None:
    """The one field of `_PICKED_FIELDS` `decision` fixes, and the value `pick`'s
    option names for it, or `None` where it fixes another or several, or the option
    names no value."""
    if decision is None or decision.fixes is None:
        return None
    fixed = decision.fixes.model_dump(exclude_none=True, exclude={"source_spec_id"})
    read = _PICKED_FIELDS.get(next(iter(fixed))) if len(fixed) == 1 else None
    if read is None:
        return None
    try:
        return next(iter(fixed)), read(pick.chosen)
    except (KeyError, ValueError):
        return None


def _with_field(requirement: Any, name: str, value: Any) -> dict[str, Any] | None:
    """`requirement` as a proposal states it, with `name` set to `value`: on its unit
    for prices, `None` where it states no unit. Current prices take no base year, so a
    switch to them drops the unit's."""
    stated = requirement.model_dump(mode="json", exclude_none=True)
    if name != _PRICES:
        return {**stated, name: value}
    unit = stated.get("unit")
    if not isinstance(unit, Mapping):
        return None
    switched = {**unit, _PRICES: value}
    if value == "current":
        switched.pop("base_year", None)
    return {**stated, "unit": switched}


def priced(pick: DecisionPick) -> bool:
    """Whether `pick` switches a part's prices, a decision admission writes."""
    return pick.slot.startswith(PRICES_SLOT_PREFIX)


def note_switch(state: dict[str, Any], pick: DecisionPick, *, resuming: bool) -> None:
    """Note the switch of `pick`'s row among the session's steps, where admission
    reads the user's prices off it (`harness.agents.planner.call.prices_answers`). Each
    entry a switch opens notes it, a switch back to an earlier option or a repeat of
    the latest included; a run `resuming` the entry on the user's answer notes it
    only where the latest switch of the row
    (`harness.agents.planner.call.prices_switched`) picked otherwise."""
    answer = _switch_answer(pick)
    if resuming:
        noted = prices_switched(answer.body)
        latest = next(
            (
                switched
                for step in reversed(session_steps(state))
                if step.kind == "answer"
                and (switched := prices_switched(step.body)) is not None
                and noted is not None
                and switched[0] == noted[0]
            ),
            None,
        )
        if noted is not None and latest == noted:
            return
    note_step(state, answer)


def user_picks(plan: Plan) -> list[str]:
    """The slots of `plan`'s decisions the user resolved, less those admission writes
    itself (`harness.plan.model.decisions.is_code_written`), such as the prices they chose: a
    ranking's count, the sum or mean of years, a share's denominator, a sum they
    agreed to add, or any other."""
    return [
        d.slot
        for d in plan.decisions
        if d.resolved_by is ResolvedBy.USER and not is_code_written(d)
    ]


def _switch_answer(pick: DecisionPick) -> Step:
    """The session's answer a switch of `pick`'s row on the plan card is, as Studio
    answers the approval card (`harness.agents.planner.call.prices_switched`)."""
    return Step(
        kind="answer",
        body={
            "result": {
                "switch": {
                    "choice_id": f"{DECISION_CHOICE_PREFIX}{pick.slot}",
                    "option_id": decision_option_id(pick.chosen),
                }
            }
        },
    )


def as_authored(plan: Plan | None) -> dict[str, Any] | None:
    """`plan` as the model wrote it, for a draft program to be read from.

    A stored plan holds the copies the split of whole-history reads added
    (`Plan.rolling_copies`) and the sums `propose_plan` added over a whole's
    open side (`Plan.whole_sums`), which the model did not write and cannot
    patch by name. The result is the plan without them
    (`harness.cards.plan_card.steps.shown_plan`,
    `harness.plan.model.requirements.without_whole_sums`), each
    reader of a sum reading its whole, and the stored plan is saved as it is.
    A whole stored with the `entities` and `across` its part settles shows
    without them (`without_stated_coverage`), since a proposal stating them is
    refused.
    """
    if plan is None:
        return None
    shown = shown_plan(plan)
    return shown.model_copy(
        update={
            "evidence_requirements": tuple(
                without_stated_coverage(requirement)
                for requirement in without_whole_sums(shown.evidence_requirements, shown.whole_sums)
            ),
            "whole_sums": (),
        }
    ).model_dump(mode="json")


def program(prior: Plan | None, state: Mapping[str, Any]) -> Draft | None:
    """`prior` as a draft program (`program_of`), `None` where there is no prior plan
    or the draft vocabulary cannot state it, so the run rebuilds it from the card's
    steps in words."""
    if prior is None:
        return None
    try:
        return program_of(prior, state)
    except InexpressibleError:
        return None


def program_of(prior: Plan, state: Mapping[str, Any]) -> Draft:
    """`prior` as a draft program, as the model wrote it (`as_authored`): each pin of a
    windowed copy or a compile read as the pin the planner stated
    (`harness.agents.planner.submit.pins.statement`), less the decisions admission
    writes itself (`harness.plan.model.decisions.is_code_written`).

    Raises:
        InexpressibleError: Where the draft vocabulary cannot state `prior`, naming why.
    """
    session = cast(SessionState, state)
    stated = statement(
        prior, to_origin=windowed_origins(session), alignments=ALIGNMENTS_SLOT.read(session)
    )
    shown = as_authored(stated)
    if shown is None:
        raise InexpressibleError("the plan shows no authored form")
    written = {d.slot for d in stated.decisions if is_code_written(d)}
    proposal = Proposal(
        question=shown.get("question"),
        answer_mode=shown.get("answer_mode"),
        decisions=tuple(d for d in shown.get("decisions") or () if d["slot"] not in written),
        evidence_requirements=tuple(
            {**r, "decision_ids": [s for s in r.get("decision_ids") or () if s not in written]}
            for r in shown.get("evidence_requirements") or ()
        ),
        answered=shown.get("answered") or (),
        declined=shown.get("declined") or (),
        removed_asks=shown.get("removed_asks") or (),
    )
    return project(proposal, Readings.from_state(state))


# The state the planner adapter and the translator keep while drafting, which a
# revision that fails leaves as it found. The parts Search answered this turn
# (`RESOLVED_STATE_PREFIX`) and the times they were answered
# (`RESOLVED_AT_STATE_PREFIX`) are not drafting state. Each holds whatever the
# switch's outcome, so a failed switch keeps them.
_DRAFTING_PREFIXES = ("planner:", "translator:")
# The other state a revision writes, which a switch that fails or is stopped
# puts back too: the plan, and the readings `store_search` stores for the
# switched sources and for the datasets the revision searches
# (`harness.agents.host.answers.store_searched_pin_readings`), with their blocks. Each
# maps to the value it is put back as when unset, since the readers take the
# readings and blocks as a list and a mapping. The blocks are the turn's whole
# spec mapping, which the turn store writes as given (`harness.turn.store`), so
# a block the revision added is deleted and one it rewrote is put back. A unit
# row's switch also settles each series it re-read
# (`harness.graph.nodes.orchestrate.reread_in_unit`), so a switch that fails leaves those unsettled,
# and records what it read the row's unread parts as (`record_units_reread`), which a
# stopped switch takes back.
_RESTORED_KEYS: Mapping[str, Any] = {
    "plan": None,
    ORCHESTRATOR_SEARCHES_KEY: [],
    ORCHESTRATOR_SPECS_KEY: {},
    ORCHESTRATOR_SPEC_WARNINGS_KEY: {},
    ORCHESTRATOR_UNIT_SETTLED_KEY: [],
    ORCHESTRATOR_UNIT_REREAD_KEY: {},
}


def statement_of(plan: Plan, state: SessionState) -> Plan:
    """`plan` as the planner states it (`harness.agents.planner.submit.pins.statement`), read with
    the windowed copies and alignments `state` holds."""
    return statement(
        plan,
        to_origin={
            copy.spec_id: copy.windowed_from for copy in WINDOWED_PINS_SLOT.read(state).values()
        },
        alignments=ALIGNMENTS_SLOT.read(state),
    )


def restorable_state(ctx: NodeCtx[GraphEvent]) -> dict[str, Any]:
    """A copy of the state a switch that fails or is stopped puts back:
    the drafting state (`_DRAFTING_PREFIXES`, less the resolved parts and their times) and
    `_RESTORED_KEYS`."""
    state = ctx.state
    kept = {key: value for key, value in state.items() if _drafting(key)}
    kept |= {key: state.get(key, unset) for key, unset in _RESTORED_KEYS.items()}
    return json.loads(json.dumps(kept))


def restore(ctx: NodeCtx[GraphEvent], before: Mapping[str, Any]) -> None:
    """Put the state back as `before` holds it, clearing any drafting key written since."""
    for key in list(ctx.state):
        if _drafting(key) and key not in before:
            ctx.state[key] = None
    for key, value in before.items():
        ctx.state[key] = value


def _drafting(key: str) -> bool:
    """Whether `key` is drafting state a failed switch puts back (`_DRAFTING_PREFIXES`)."""
    return key.startswith(_DRAFTING_PREFIXES) and not key.startswith(
        (RESOLVED_STATE_PREFIX, RESOLVED_AT_STATE_PREFIX)
    )


__all__ = [
    "Applied",
    "Outcome",
    "Redraft",
    "Refused",
    "SwitchContext",
    "as_authored",
    "note_switch",
    "offered_slots",
    "picked_revision",
    "program_of",
    "proposal_patch",
    "switch_context",
    "switch_outcome",
]
