"""Lowers a draft program to the `propose_plan` arguments."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from harness.agents.planner.draft.lower_ops import (
    Lowering,
    Site,
    add,
    add_pooled_share,
    bodies_totalled,
    by_sector,
    default_decision,
    derived_breakdown,
    feeds,
    free_id,
    input_id,
    leaves_sector_out,
    left_out,
    lists_sectors,
    lower_change_over,
    lower_filter,
    lower_top_n,
    one_span,
    one_span_when_collapsed,
    open_upstream,
    own_read,
    quotient_keys,
    requirement_inputs,
    same_years,
    scope_not_taken,
    shown_apart,
    sides_held,
    sides_populated,
    stated_side,
    totalled_side,
    totals_across,
)
from harness.agents.planner.draft.lower_reads import (
    change_asks,
    collapses_years,
    keeps_years,
    lower_read,
    read_before_change,
    reads_total_beside,
)
from harness.agents.planner.draft.model import (
    DECLINE_CODES,
    PICK_OPS,
    PICKED_FIXES,
    PLACE_WORD,
    SECTOR,
    YEARS,
    Draft,
    DraftError,
    Op,
    Party,
    Picked,
    Problem,
    Readings,
    Step,
    asks_served,
    check,
    inputs,
    share_over,
)
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINE_OPTION
from harness.plan.checks.references import AnswerMode
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.terms.parties import BREAKDOWN_WORDS, on_side


@dataclass(frozen=True)
class Lowered:
    """A draft's lowering: the `propose_plan` arguments, the site of each decision slot
    lowering wrote (`Site`), and why each share answers no party apart (`Lowering.unkeyed`)."""

    proposal: Proposal
    sites: Mapping[str, Site]
    unkeyed: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


def lower(draft: Draft, readings: Readings) -> Proposal:
    """The `propose_plan` arguments `draft` stands for, given what the turn holds
    (`lowered`)."""
    return lowered(draft, readings).proposal


def lowered(draft: Draft, readings: Readings) -> Lowered:
    """The `propose_plan` arguments `draft` stands for, given what the turn holds, and
    the site of each decision slot they hold.

    Pure: the same draft and readings give the same proposal. Raises `DraftError`
    with every problem found when the draft cannot be lowered. A field of a step's
    `picked` that lowering left unused is a `picked_not_used` problem, whose fix is the
    step without it, so every dropped pick is said.

    An ask in `draft.removed_asks` goes in the proposal's `removed_asks`, and the
    steps that answered only removed asks, with the steps only they read, are left out.
    """
    state = _lowering(draft, readings)
    draft, consumers = state.draft, state.consumers
    if not state.problems:
        state.problems += _picks_not_used(state)
    if state.problems:
        raise DraftError(state.problems)
    answered: dict[int, list[str]] = {}
    for step in draft.steps:
        for ask in step.ask:
            # A read over every country answers through the place-level filter after it.
            answered.setdefault(ask, []).append(
                state.outputs.get(step.id) or input_id(state, step.id)
            )
    read_ids = {step.id for step in draft.steps if step.op is Op.READ}
    computed = all(consumers.get(read) or read in state.outputs for read in read_ids)
    proposal = Proposal(
        question=readings.question,
        answer_mode=AnswerMode.COMPUTED if computed else AnswerMode.SERIES,
        decisions=tuple(state.decisions),
        evidence_requirements=tuple(state.requirements),
        answered=tuple(
            {"ask": ask, "outputs": outputs} for ask, outputs in sorted(answered.items())
        ),
        declined=tuple(
            {
                "ask": readings.asks[d.ask].text if d.ask < len(readings.asks) else str(d.ask),
                "code": d.why
                if d.why in DECLINE_CODES
                else UnsupportedOperation.NO_OPERATION_COVERS,
                "ask_ref": d.ask,
            }
            for d in draft.declined
        ),
        removed_asks=tuple(sorted(set(draft.removed_asks))),
    )
    return Lowered(proposal=proposal, sites=dict(state.sites), unkeyed=state.unkeyed)


def unexplained_declines(draft: Draft) -> tuple[int, ...]:
    """The asks `draft` declines in words of its own, which no code of `DECLINE_CODES` states."""
    return tuple(decline.ask for decline in draft.declined if decline.why not in DECLINE_CODES)


def lowered_for(draft: Draft, readings: Readings, asks: Collection[int]) -> Lowered:
    """The part of `draft` that answers `asks`, lowered as the whole draft lowers it: the
    requirements their outputs reach and the decisions those cite, and no decline. The whole
    is lowered first, since what a step lowers to depends on the steps that read it: a total
    whose years a change compares keeps them in the part without the change.

    Where the whole does not lower, the part is lowered alone and taken only where each of
    its requirements is the one the whole holds, less its invalid steps (`_valid_steps`).
    Raises `DraftError` with the part's own problems where it has any, else with the whole's.
    """
    try:
        whole = lowered(draft, readings)
    except DraftError as refused:
        serves = asks_served(draft)
        kept = {step.id for step in draft.steps if set(serves[step.id]) & set(asks)}
        if own := [found for found in refused.problems if found.step in kept]:
            raise DraftError(own) from refused
        steps = tuple(
            step.model_copy(update={"ask": tuple(ask for ask in step.ask if ask in asks)})
            for step in draft.steps
            if step.id in kept
        )
        part = lowered(Draft(steps=steps), readings)
        held = {r["id"]: r for r in _lowering(_valid_steps(draft), readings).requirements}
        if any(held.get(r["id"]) != r for r in part.proposal.evidence_requirements):
            raise
        return part
    return replace(whole, proposal=_cut(whole.proposal, asks, {s.id for s in draft.steps}))


def _valid_steps(draft: Draft) -> Draft:
    """`draft` without the steps `check` refuses and every step resting on one."""
    try:
        check(draft)
    except DraftError as refused:
        gone = {found.step for found in refused.problems}
    else:
        return draft
    steps: list[Step] = []
    for step in draft.steps:
        if step.id in gone or not gone.isdisjoint(inputs(step)):
            gone.add(step.id)
        else:
            steps.append(step)
    return draft.model_copy(update={"steps": tuple(steps)})


def _cut(proposal: Proposal, asks: Collection[int], step_ids: Collection[str]) -> Proposal:
    """`proposal` with the outputs of `asks` alone, what they reach, and no decline;
    `step_ids` are the draft's own steps."""
    answered = tuple(answer for answer in proposal.answered if answer["ask"] in asks)
    requirements = {r["id"]: r for r in proposal.evidence_requirements}
    outputs = {output for answer in answered for output in answer["outputs"]}
    reached: set[str] = set()
    pending = list(outputs)
    while pending:
        requirement = requirements[reference := pending.pop()]
        if reference in reached:
            continue
        reached.add(reference)
        pending += requirement_inputs(requirement)
        if whole_of := requirement.get("whole_of"):
            pending.append(whole_of["part"])
    kept = tuple(r for r in proposal.evidence_requirements if r["id"] in reached)
    cited = {slot for r in kept for slot in r.get("decision_ids", ())}
    # A read answers through the place-level filter lowering put after it.
    series = any(
        requirements[output]["kind"] == "dataset"
        or (requirements[output]["kind"] == "filter" and output not in step_ids)
        for output in outputs
    )
    return replace(
        proposal,
        answer_mode=AnswerMode.SERIES if series else AnswerMode.COMPUTED,
        decisions=tuple(d for d in proposal.decisions if d["slot"] in cited),
        evidence_requirements=kept,
        answered=answered,
        declined=(),
        removed_asks=(),
    )


def _lowering(draft: Draft, readings: Readings) -> Lowering:
    """Every step of `draft` lowered on `readings`, with the problems found, which
    `lowered` raises, in the draft's own steps."""
    check(draft)
    uncovered = _declines_cover(draft, readings)
    state = _opened(without_removed(draft), readings)
    state = _opened(_reads_feeding(state), readings)
    totals = _totals_beside(state)
    if totals:
        state = _opened(_with_totals(state, totals), readings)
    state.problems += uncovered
    for step in state.draft.steps:
        _lower_step(state, step)
    for step in state.draft.steps:
        _sum_marked_years(state, step)
    if totals:
        origins = {total.id: step_id for step_id, total in totals.items()}
        found = [_in_draft_steps(each, origins) for each in state.problems]
        state.problems = [each for i, each in enumerate(found) if each not in found[:i]]
    return state


def _opened(draft: Draft, readings: Readings) -> Lowering:
    """The state lowering `draft` starts from."""
    steps = check(draft)
    consumers: dict[str, list[Step]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(inputs(step)):
            consumers.setdefault(ref, []).append(step)
    return Lowering(draft=draft, readings=readings, steps=steps, consumers=consumers)


def _reads_feeding(state: Lowering) -> Draft:
    """The draft of `state` with each read off the asks it only feeds (`_only_feeds`)."""
    steps = [
        step.model_copy(
            update={"ask": tuple(ask for ask in step.ask if not _only_feeds(state, step, ask))}
        )
        if step.op is Op.READ and step.ask
        else step
        for step in state.draft.steps
    ]
    return state.draft.model_copy(update={"steps": tuple(steps)})


def _only_feeds(state: Lowering, read: Step, ask: int) -> bool:
    """Whether `read`, which states that it answers `ask`, is only what the ask's answer is
    computed from: it holds a side member by member that nobody named and the ask does not
    list (`Ask.by`), and another step answering the ask rests on it through a total across
    that side. Each ask is judged by its own steps, so a part of the draft settles it as the
    whole does."""
    asks = state.readings.asks
    listed = asks[ask].by if ask < len(asks) else ()
    sides = [
        side
        for side in sides_populated(state, read)
        if not any(on_side(side, word) for word in listed)
    ]
    return any(
        totals_across(state, step, read, side)
        for step in state.draft.steps
        if step.op is not Op.READ and ask in step.ask
        for side in sides
    )


def _totals_beside(state: Lowering) -> dict[str, Step]:
    """The total over all its years each aggregate needs beside itself, by the aggregate's
    id: one a change reads per year, and another step reads for an ask across the years
    (`reads_total_beside`). The total takes the asks the aggregate answers, unless it is a
    sum and the change answers them too, which leaves the yearly figures to answer them."""
    totals: dict[str, Step] = {}
    for step in state.draft.steps:
        if step.op is not Op.AGGREGATE or not reads_total_beside(state, step):
            continue
        yearly = step.how in (None, "sum") and set(step.ask) <= change_asks(state, step)
        totals[step.id] = step.model_copy(
            update={
                "id": free_id(state, f"{step.id}_total", also=[t.id for t in totals.values()]),
                "over": YEARS,
                "ask": () if yearly else step.ask,
                "picked": None,
            }
        )
    return totals


def _with_totals(state: Lowering, totals: Mapping[str, Step]) -> Draft:
    """The draft of `state` with each of `totals` after the aggregate it stands beside, and
    each step that needs one figure of that aggregate reading the total."""
    beside = {step_id: reads_total_beside(state, state.steps[step_id]) for step_id in totals}
    steps: list[Step] = []
    for step in state.draft.steps:
        refs = {
            name: totals[ref].id
            for name in _INPUT_FIELDS
            if (ref := getattr(step, name)) in totals and step in beside[ref]
        }
        if step.id not in totals:
            steps.append(step.model_copy(update=refs))
            continue
        total = totals[step.id]
        left = () if total.ask else step.ask
        steps += [step.model_copy(update={"ask": left}), total]
    return state.draft.model_copy(update={"steps": tuple(steps)})


# The fields of a step that name the steps it reads (`inputs`).
_INPUT_FIELDS = ("of", "with_", "per")


def _in_draft_steps(found: Problem, origins: Mapping[str, str]) -> Problem:
    """`found` naming, for each total lowering put beside an aggregate, the aggregate."""
    named = ("id", "of", "with", "per")
    return replace(
        found,
        step=origins.get(found.step, found.step),
        fix=tuple(
            {k: origins.get(v, v) if k in named else v for k, v in step.items()}
            for step in found.fix
        ),
    )


def _declines_cover(draft: Draft, readings: Readings) -> list[Problem]:
    """A `field_missing` problem on `declined` for a draft with no steps that leaves
    an ask the brief lists neither declined nor removed: no step answers it, and a
    plan of declines alone ends the entry."""
    if draft.steps:
        return []
    covered = {decline.ask for decline in draft.declined} | set(draft.removed_asks)
    left = [str(ask) for ask in range(len(readings.asks)) if ask not in covered]
    if not left:
        return []
    return [
        Problem(
            "",
            "declined",
            "field_missing",
            f"no step answers ask {', '.join(left)}: send the steps that answer it, or "
            "decline it too",
        )
    ]


def shares_of_one_total(draft: Draft, readings: Readings) -> frozenset[str]:
    """The ids of the share steps of `draft` that lowering on `readings` makes a share
    of one total, which hold no picked share denominator (`scope_not_taken`); empty
    where the draft is malformed, whose problems lowering reports."""
    try:
        return frozenset(_lowering(draft, readings).one_total)
    except DraftError:
        return frozenset()


def lists_for_totals(draft: Draft, readings: Readings) -> list[Problem]:
    """Each sum of `draft` by an open side that answers only asks totalling across that side
    and listing none, as a `field_not_taken` problem whose fix is the sum without its `by`.

    The sum has one reading where no other step reads it and none answers its asks beside
    it, so its fix changes no other answer. Empty where the draft is malformed, whose problems
    lowering reports."""
    try:
        state = _lowering(draft, readings)
    except DraftError:
        return []
    answering = Counter(ask for step in draft.steps for ask in step.ask)
    found = []
    for step in draft.steps:
        if (
            step.op is not Op.AGGREGATE
            or step.of is None
            or step.how not in (None, "sum")
            or step.by in (None, SECTOR)
            or not step.ask
            or state.consumers.get(step.id)
            or any(ask >= len(readings.asks) or answering[ask] > 1 for ask in step.ask)
        ):
            continue
        side = totalled_side(state, step.id)
        asks = [readings.asks[ask] for ask in step.ask]
        if side is None or any(
            ask.by or not any(on_side(side, word) for word in ask.over) for ask in asks
        ):
            continue
        fixed = step.model_copy(update={"by": None})
        found.append(
            Problem(
                step.id,
                "by",
                "field_not_taken",
                f"the ask totals across every {side}, so {step.id} takes no by",
                fix=(fixed.model_dump(mode="json", by_alias=True, exclude_defaults=True),),
            )
        )
    return found


# The picks of `Picked`, by field, in words for a problem naming one.
_PICK_NAMES = {"n": "count", "years": "sum or mean of the years", "scope": "share denominator"}


def _picks_not_used(state: Lowering) -> list[Problem]:
    """A `picked_not_used` problem for each field of a step's `picked` lowering left
    unused, as on a step whose asks the draft marks across years nowhere or whose
    span is one year: the fix is the step without it."""
    problems: list[Problem] = []
    for step in state.draft.steps:
        picked = step.picked
        if picked is None:
            continue
        unused = [
            name
            for name in PICK_OPS
            if getattr(picked, name) is not None and (step.id, name) not in state.used
        ]
        if not unused:
            continue
        kept = picked.model_copy(update=dict.fromkeys(unused))
        fixed = step.model_copy(update={"picked": kept if kept != Picked() else None}).model_dump(
            mode="json", by_alias=True, exclude_defaults=True
        )
        problems.append(
            Problem(
                step.id,
                "picked",
                "picked_not_used",
                f"the user's pick of the {', '.join(_PICK_NAMES[name] for name in unused)} "
                f"applies to nothing {step.id} writes",
                fix=(fixed,),
            )
        )
    return problems


def without_removed(draft: Draft) -> Draft:
    """`draft` without the steps that answer only asks the user's change removed, nor
    the steps only those read, and with the removed asks struck from every step left.
    A step a kept step reads is kept, whatever asks it answered."""
    removed = set(draft.removed_asks)
    if not removed:
        return draft
    consumers: dict[str, list[str]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(inputs(step)):
            consumers.setdefault(ref, []).append(step.id)
    dropped: set[str] = set()
    for step in reversed(draft.steps):
        readers = consumers.get(step.id, [])
        unread = all(reader in dropped for reader in readers)
        if (set(step.ask) <= removed if step.ask else readers) and unread:
            dropped.add(step.id)
    return draft.model_copy(
        update={
            "steps": tuple(
                step.model_copy(update={"ask": tuple(a for a in step.ask if a not in removed)})
                for step in draft.steps
                if step.id not in dropped
            )
        }
    )


def _lower_step(state: Lowering, step: Step) -> None:
    match step.op:
        case Op.READ:
            lower_read(state, step)
        case Op.AGGREGATE:
            _lower_aggregate(state, step)
        case Op.TOP_N:
            lower_top_n(state, step)
        case Op.SHARE_OF_TOTAL:
            _lower_share_of_total(state, step)
        case Op.SHARE_OF:
            _lower_share_of(state, step)
        case Op.CHANGE_OVER:
            lower_change_over(state, step)
        case Op.COMPARE:
            _lower_compare(state, step)
        case Op.JOIN:
            assert step.of is not None
            assert step.with_ is not None
            add(
                state,
                step,
                {
                    "kind": "join",
                    "left_id": input_id(state, step.of),
                    "right_id": input_id(state, step.with_),
                },
            )
        case Op.FILTER:
            lower_filter(state, step)


def _lower_aggregate(state: Lowering, step: Step) -> None:
    assert step.of is not None
    collapses = collapses_years(state, step)
    apart = leaves_sector_out(step) and lists_sectors(state, step)
    without = left_out(state, step)
    read = own_read(state, step) if apart else input_id(state, step.of)
    add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": read,
            "reduction": step.how or "sum",
            "group_by": _group_by(state, step, collapses=collapses),
            **stated_side(state, read, step.by, without=without),
            **({"without": without} if without else {}),
        },
    )
    if collapses:
        one_span(state, step.id)


def _group_by(state: Lowering, step: Step, *, collapses: bool) -> list[str]:
    """What aggregate `step` groups its input by, where it puts its years to one figure
    (`collapses`) and where it keeps them."""
    assert step.of is not None
    group_by: list[str] = []
    # A total over the years that answers an ask keeps its parties' labels.
    if (step.by is not None and step.by != SECTOR) or (
        step.by is None and collapses and step.ask and _one_party_per_side(state, step.of)
    ):
        group_by.append("entity")
    if not collapses:
        group_by.append("period")
    if step.by == SECTOR:
        group_by.append("breakdown")
    return group_by


def _one_party_per_side(state: Lowering, step_id: str) -> bool:
    """Whether every read under `step_id` names one party on each side it names, and
    none read member by member or broken down by sector. Grouping such a result by
    `entity` changes no figure and keeps the parties' labels on it."""
    reads = state.reads_of(step_id)
    if not _keeps_roles(state, step_id):
        return False
    for read in reads:
        parties = state.parties.get(read.id, ())
        roles = [party.role for party in parties]
        if (
            not parties
            or len(set(roles)) != len(roles)
            or any(party.members for party in parties)
            or derived_breakdown(state, read) is not None
        ):
            return False
    return bool(reads)


def _keeps_roles(state: Lowering, requirement_id: str) -> bool:
    """Whether the rows of `requirement_id` still carry their parties: no aggregate
    on the way from the reads summed them away by grouping without `entity`."""
    lowered = {r["id"]: r for r in state.requirements}
    pending = [requirement_id]
    while pending:
        requirement = lowered.get(pending.pop())
        if requirement is None:
            continue
        if requirement["kind"] == "aggregate" and "entity" not in requirement["group_by"]:
            return False
        pending += requirement_inputs(requirement)
    return True


def _sum_marked_years(state: Lowering, step: Step) -> None:
    """Total the years of a step whose asks are all marked across years and whose
    result still spans several: an aggregate summing each party's years, which
    answers those asks in the step's place, with the sum shown on the card as a
    default the user can change to an average, or the user's pick of the two
    (`Step.picked`). A ranking sums its own years, and a result holding a side member by
    member is left as it is: summing would also sum that side away.

    An aggregate that keeps its years for a change (`keeps_years`) is totalled beside
    the change, but not where the change answers its every ask and it states no other
    reduction than a sum. One a change reads that states its reduction is totalled by
    it, over the rows the aggregate itself reads, so the figure is the one it gives with
    no change after it."""
    if not step.ask or step.op is Op.TOP_N or not state.marked(step.ask):
        return
    picked = step.picked.years if step.picked is not None else None
    kept = step.op is Op.AGGREGATE and keeps_years(state, step)
    changed = step.op is Op.AGGREGATE and feeds(state, step, Op.CHANGE_OVER)
    # With its years kept for another step than the change, a stated sum is the default
    # the card offers to change.
    stated = step.how if changed and picked is None and (kept or step.how != "sum") else None
    summed = picked is None and stated in (None, "sum")
    if kept and summed and set(step.ask) <= change_asks(state, step):
        return
    span = state.periods.get(step.id)
    if span is None or span[0] == span[1]:
        return
    reads = state.reads_of(step.id)
    if not kept and any(state.across.get(read.id) for read in reads):
        return
    total = free_id(state, f"{step.id}_total")
    if stated is not None:
        yearly = next(r for r in state.requirements if r["id"] == step.id)
        add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": yearly["input_id"],
                "reduction": stated,
                "group_by": _group_by(state, step, collapses=True),
                **({"by": yearly["by"]} if "by" in yearly else {}),
                **({"without": yearly["without"]} if "without" in yearly else {}),
            },
            id_=total,
        )
        one_span(state, total)
        state.outputs[step.id] = total
        return
    if kept:
        group_by = [c for c in _group_by(state, step, collapses=False) if c != "period"]
    else:
        named = all(state.parties.get(read.id) for read in reads) and _keeps_roles(state, step.id)
        group_by = ["entity"] if named else []
    slot = f"{total}_years"
    if picked is not None:
        state.used.add((step.id, "years"))
    state.sites[slot] = Site("years", (step.id,))
    reduction = picked or "sum"
    state.decisions.append(
        default_decision(
            slot,
            description="How the years are put to one figure.",
            options=["sum", "mean"],
            chosen=reduction,
            picked=picked,
            rationale="The ask puts several years to one figure and names no way.",
            fixes=[PICKED_FIXES["years"]],
        )
    )
    add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": step.id,
            "reduction": reduction,
            "group_by": group_by,
            **(stated_side(state, step.id, step.by) if "entity" in group_by else {}),
            "decision_ids": [slot],
        },
        id_=total,
    )
    one_span(state, total)
    state.outputs[step.id] = total


def _lower_compare(state: Lowering, step: Step) -> None:
    assert step.of is not None and step.with_ is not None
    left_id, right_id = same_years(
        state,
        step,
        bodies_totalled(state, input_id(state, step.of)),
        bodies_totalled(state, input_id(state, step.with_)),
    )
    left_sides, right_sides = _member_sides(state, left_id), _member_sides(state, right_id)
    # Two sides holding the same places member by member cannot be paired member by
    # member, and their totals answer another question (`_member_sides`).
    matched = left_sides == right_sides and _spans_places(left_sides)
    _sides_read_whole(state, step, {"of": left_id, "with_": right_id}, pool=not matched)
    left = {"input_id": left_id}
    right = {"input_id": right_id}
    if step.how != "sum":
        add(state, step, {"kind": "comparison", "minuend": left, "subtrahend": right})
        one_span_when_collapsed(state, step)
        return
    slot = f"{step.id}_combine"
    picked = state.readings.picks.get(slot) or state.readings.picks.get("combine")
    if picked is not None and picked != COMBINE_OPTION:
        shown_apart(state, step)
    state.decisions.append(
        {
            "slot": slot,
            "description": "Whether the two series are added into one total.",
            "options": [COMBINE_OPTION, "show them separately"],
            "chosen": COMBINE_OPTION,
            "resolved_by": "user" if picked == COMBINE_OPTION else "planner_default",
            "rationale": "The question adds them.",
        }
    )
    if not state.consumers.get(step.id):
        # A sum another step reads stays: the server takes out only a sum no step reads.
        state.sites[slot] = Site("separate", (step.id,))
    add(state, step, {"kind": "sum_of", "left": left, "right": right, "decision_ids": [slot]})
    one_span_when_collapsed(state, step)


def _sides_read_whole(
    state: Lowering,
    step: Step,
    inputs: Mapping[str, str],
    *,
    pool: bool = True,
    ratio: bool = False,
    by: str | None = None,
) -> None:
    """A `side_read_whole` problem for a step over two results that takes a read holding
    every member of a side nobody named as one of them, `inputs` each side's field and
    the requirement it reads as lowered: the read itself, or its years totalled per
    party (`same_years`). The side cannot say which member it takes, so admission
    refuses it (`harness.plan.shapes.roles.open_on_whole_side`). With `pool`, the fix totals each
    such read per period, once however many sides take it, and points the step at the
    total, keeping apart the parties of role `by`, which a share answers one by one.
    Without it, a total answers another question than the step asks, so the
    problem names the members to read instead and offers no fix, and with `ratio`, a
    share of another side that a ratio answers member by member, it names that ratio."""
    lowered = {r["id"]: r for r in state.requirements}
    whole: dict[str, str] = {}
    for name, lowered_id in inputs.items():
        ref = getattr(step, name)
        if ref is None or state.steps[ref].op is not Op.READ or not state.across.get(ref):
            continue
        read = input_id(state, ref)
        taken = lowered.get(lowered_id, {})
        if lowered_id == read or (
            taken.get("kind") == "aggregate"
            and taken.get("input_id") == read
            and "entity" in taken.get("group_by", ())
        ):
            whole[name] = ref
    if not whole:
        return
    if not pool:
        said = "; ".join(
            f"{ref} reads every {', '.join(state.across[ref])} and names none"
            for ref in dict.fromkeys(whole.values())
        )
        state.problems.append(
            Problem(
                step.id,
                next(iter(whole)).rstrip("_"),
                "side_read_whole",
                f"{said}, so {step.id} cannot pair their members; "
                + ("write how=ratio to divide member by member, " if ratio else "")
                + "name the members the answer needs in each read, or keep one side open "
                "on one read only",
            )
        )
        return
    totals: dict[str, str] = {}
    for ref in dict.fromkeys(whole.values()):
        totals[ref] = free_id(state, f"{ref}_total", also=totals.values())
    fix = [
        {"id": total, "op": Op.AGGREGATE.value, "of": ref} | ({"by": by} if by else {})
        for ref, total in totals.items()
    ]
    fix.append(
        step.model_copy(update={name: totals[ref] for name, ref in whole.items()}).model_dump(
            mode="json", by_alias=True, exclude_defaults=True
        )
    )
    said = "; ".join(
        f"{ref} reads every {', '.join(state.across[ref])} and names none" for ref in totals
    )
    state.problems.append(
        Problem(
            step.id,
            next(iter(whole)).rstrip("_"),
            "side_read_whole",
            f"{said}, so {step.id} cannot say which it takes; total it per period first",
            fix=tuple(fix),
        )
    )


def _lower_share_of_total(state: Lowering, step: Step) -> None:
    """Each member's share of the whole of side `over`: a pooled share over a read
    holding that side open, else a share of the total Search reads for the part's whole."""
    assert step.of is not None and step.over is not None
    part = state.steps[step.of]
    of = input_id(state, step.of)
    if step.over == SECTOR and by_sector(part):
        assert part.of is not None
        # Each sector's share of the total of every sector: the by-sector total's
        # input summed over its sectors, in the periods the part keeps.
        lowered = next(r for r in state.requirements if r["id"] == part.id)
        whole_id = free_id(state, f"{step.id}_whole")
        add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": lowered["input_id"],
                "reduction": lowered["reduction"],
                "group_by": [c for c in lowered["group_by"] if c != "breakdown"],
                **({"without": lowered["without"]} if "without" in lowered else {}),
            },
            id_=whole_id,
        )
        add_pooled_share(state, step, of, whole_id, axis=SECTOR)
        return
    if step.over == SECTOR and part.op is Op.READ:
        # Each sector's share of the read's total: its sectors totalled, then their sum.
        sectors_id = free_id(state, f"{step.id}_sectors")
        whole_id = free_id(state, f"{step.id}_whole")
        for requirement_id, group_by in (
            (sectors_id, ["period", "breakdown"]),
            (whole_id, ["period"]),
        ):
            add(
                state,
                step,
                {"kind": "aggregate", "input_id": of, "reduction": "sum", "group_by": group_by},
                id_=requirement_id,
            )
        add_pooled_share(state, step, sectors_id, whole_id, axis=SECTOR)
        return
    if open_upstream(state, part, step.over):
        add_pooled_share(state, step, of, of, axis=step.over)
        return
    if part.op is not Op.READ:
        state.problems.append(
            Problem(
                step.id,
                "of",
                "whole_needs_read",
                "share_of_total takes a read, or an aggregate by sector over sector; "
                "for a share of another step's total, use share_of with how=share",
            )
        )
        return
    # The read itself, which `of` may name through the place-level filter after it.
    lowered = next((r for r in state.requirements if r["id"] == step.of), None)
    if lowered is None:
        # The read did not lower; its own problem says why.
        return
    scope_not_taken(state, step)
    whole_id = free_id(state, f"{step.of}_whole")
    add(
        state,
        step,
        {
            "kind": "dataset",
            "measure": lowered["measure"],
            "period": dict(lowered["period"]),
            "whole_of": {"part": step.of, "axis": step.over},
        },
        id_=whole_id,
    )
    add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": of},
            "denominator": {"input_id": whole_id},
        },
    )


def _lower_share_of(state: Lowering, step: Step) -> None:
    assert step.of is not None and step.per is not None
    if (
        step.how == "share"
        and by_sector(state.steps[step.of])
        and state.reads_of(step.per) == state.reads_of(step.of)
    ):
        # Each sector's share of a total of the same reads: keyed on sector, every
        # sector over the one total.
        add_pooled_share(
            state,
            step,
            input_id(state, step.of),
            input_id(state, step.per),
            axis=SECTOR,
            over=share_over(step),
        )
        return
    numerator, denominator = same_years(
        state,
        step,
        bodies_totalled(state, input_id(state, step.of)),
        bodies_totalled(state, input_id(state, step.per)),
    )
    top, bottom = _member_sides(state, numerator), _member_sides(state, denominator)
    # A share of a read in itself, or of a result resting on that read, is each member's
    # share of the read's one total.
    whole = step.how == "share" and _rests_on(state, numerator, denominator)
    side = totalled_side(state, numerator)
    if (
        step.how == "share"
        and side is not None
        and not sides_held(state, denominator)
        and state.reads_of(step.per) == state.reads_of(step.of)
    ):
        # Each member's part of one total of the same reads, as a share by sector is.
        add_pooled_share(state, step, numerator, denominator, axis=side, over=share_over(step))
        one_span_when_collapsed(state, step)
        return
    key = _member_key(step, top, () if whole else bottom)
    if key is not None and key.get("denominator_scope") == "pooled":
        if whole and numerator != denominator:
            # A result resting on the read, such as its ranking, over that read: each
            # member's share of the read's total in each period.
            denominator = _period_total(state, step, denominator)
        # Each member's share of one total: the card states that total as a choice.
        add_pooled_share(
            state, step, numerator, denominator, axis=key["axis"], over=share_over(step)
        )
        one_span_when_collapsed(state, step)
        return
    scope_not_taken(state, step)
    if key is None:
        # A numerator holding places member by member is answered per member or not at
        # all: a total of it answers another question.
        pool = not top or not _spans_places(top, bottom)
        as_ratio = _member_key(step.model_copy(update={"how": "ratio"}), top, bottom)
        _sides_read_whole(
            state,
            step,
            {"of": numerator, "per": denominator},
            pool=pool,
            ratio=as_ratio is not None,
            by=_shared_role(state, step, numerator, denominator) if step.how != "ratio" else None,
        )
        key = _named_key(state, step, numerator, denominator)
    body: dict[str, Any] = {
        "kind": "quotient_of" if step.how == "ratio" else "share_of",
        "numerator": {"input_id": numerator},
        "denominator": {"input_id": denominator},
        **(key or {}),
        **share_over(step),
    }
    if key is None and step.how == "ratio" and (keys := quotient_keys(state, step)) is not None:
        body["axis"], body["denominator_axis"] = keys
    add(state, step, body)
    one_span_when_collapsed(state, step)


def _named_key(
    state: Lowering, step: Step, numerator: str, denominator: str
) -> dict[str, str] | None:
    """The key a share answers each named party on: the role both its sides hold the same
    parties of one by one (`_shared_role`), each party over its own total. `None` for a
    quotient, whose keys are `quotient_keys`', where the sides share no such role, and
    where the keyed shares would be put together (`_put_together`), which gives no share.
    `Lowering.unkeyed` keeps why, for the refusal of an answer that loses the side."""
    if step.how == "ratio":
        return None
    role = _shared_role(state, step, numerator, denominator)
    if role is None:
        one, other = _named_parties(state, numerator), _named_parties(state, denominator)
        state.unkeyed[step.id] = {
            each: f"its two sides do not hold the same {each} parties one by one"
            for each in one
            if one[each] and other.get(each) and one[each] != other[each]
        }
        return None
    if (why := _put_together(state, step, numerator, denominator)) is not None:
        state.unkeyed[step.id] = {role: why}
        return None
    return {"axis": role, "denominator_scope": "per_axis"}


def _put_together(state: Lowering, step: Step, *sides: str) -> str | None:
    """What puts the shares of `step`, taken party by party, together into one figure, in the
    draft's words: an aggregate after it, or, where a side keeps several years, a ranking or an ask
    marked across years (`_sum_marked_years`). A change compares two of the share's years and adds
    none, so a ranking or a marked ask after one puts none together (`read_before_change`).
    `None` where nothing does."""
    yearly = (step, *read_before_change(state, step))
    if feeds(state, step, Op.AGGREGATE):
        named = [reader.id for reader in yearly if reader.op is Op.AGGREGATE]
        return f"{next(iter(named), 'an aggregate after it')} puts its shares together"
    if all(
        _totals_years(state, side)
        or ((span := state.periods.get(side)) is not None and span[0] == span[1])
        for side in sides
    ):
        return None
    ranked = [reader for reader in yearly if reader.op is Op.TOP_N]
    marked = [(reader, ask) for reader in yearly for ask in reader.ask if state.marked((ask,))]
    if ranked:
        return f"{ranked[0].id} puts its yearly shares together"
    if not marked:
        return None
    reader, ask = marked[0]
    why = f"ask {ask}, across years, puts its yearly shares together"
    if len(marked) == 1 and any(ask in s.ask for s in state.draft.steps if s.id != reader.id):
        why += f"; take ask {ask} off {reader.id}"
    return why


def _totals_years(state: Lowering, side: str) -> bool:
    """Whether `side`, as lowered, is a total over its years."""
    return any(
        r["id"] == side and r["kind"] == "aggregate" and "period" not in r["group_by"]
        for r in state.requirements
    )


def _shared_role(state: Lowering, step: Step, left: str, right: str) -> str | None:
    """The one role lowered requirements `left` and `right`, the two sides of share
    `step`, both hold the same parties of, one by one (`_named_parties`): several
    parties, or one group read by member that something splits (`_split`), or the open side
    both are totalled by (`totalled_side`). `None` where no
    role or several are such, and where the share's `over` totals across it."""
    side = totalled_side(state, left)
    if side is not None and side == totalled_side(state, right):
        return side if step.over != side else None
    one, other = _named_parties(state, left), _named_parties(state, right)
    shared = [
        role
        for role, parties in one.items()
        if other.get(role) == parties
        and (
            len(parties) > 1
            or (any(party.members for party in parties) and _split(state, step, role, left, right))
        )
    ]
    return shared[0] if len(shared) == 1 and step.over != shared[0] else None


def _split(state: Lowering, step: Step, role: str, *sides: str) -> bool:
    """Whether something states that share `step` answers each member of the group both its
    `sides` name in `role`: the program, by totalling both sides by that role, or an ask the
    share reaches, by listing it (`Ask.by`). A share of the group is one figure otherwise."""
    asks = state.readings.asks
    listed = [word for n in state.asks_reached(step) if n < len(asks) for word in asks[n].by]
    if any(on_side(role, word) for word in listed):
        return True
    return all(_totalled_by(state, side, role) for side in sides)


def _totalled_by(state: Lowering, side: str, role: str) -> bool:
    """Whether the rows of `side`, as lowered, are a total the draft states by `role`, itself
    or under a filter or the server's own total of its years."""
    lowered = next((r for r in state.requirements if r["id"] == side), None)
    if lowered is None or lowered["kind"] not in ("aggregate", "filter"):
        return False
    stated = state.steps.get(side)
    if stated is not None and stated.op is Op.AGGREGATE and stated.by in BREAKDOWN_WORDS:
        return on_side(role, stated.by)
    return _totalled_by(state, lowered["input_id"], role)


def _named_parties(state: Lowering, requirement_id: str) -> dict[str, frozenset[Party]]:
    """The parties the rows of lowered requirement `requirement_id` hold one by one, by
    the role a read names them in, a group with whether it is read by member: a read's
    own, less those a filter leaves out, kept through an aggregate summing by `entity`.
    An aggregate sums away each side it leaves a member out of but the one it totals by, whose
    others it keeps, and one without `entity` sums them all into one figure, an average or peak is no
    part or whole of a share, and any other step holds none here."""
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return {}
    match requirement["kind"]:
        case "dataset":
            named: dict[str, frozenset[Party]] = {}
            for party in state.parties.get(requirement_id, ()):
                if party.role is not None:
                    named[party.role] = named.get(party.role, frozenset()) | {party}
            return named
        case "aggregate" if (
            "entity" in requirement["group_by"] and requirement["reduction"] == "sum"
        ):
            held = _named_parties(state, requirement["input_id"])
            gone = requirement.get("without") or ()
            if (by := requirement.get("by")) is not None:
                names = {one["name"] for one in gone if one["role"] == by}
                kept = frozenset(p for p in held.get(by, ()) if p.name not in names)
                return {by: kept} if kept else {}
            return {
                role: parties
                for role, parties in held.items()
                if not any(on_side(role, one["role"]) for one in gone)
            }
        case "filter":
            held = _named_parties(state, requirement["input_id"])
            for predicate in requirement["predicates"]:
                role = predicate.get("role")
                if predicate["kind"] == "member_in":
                    for one in predicate["members"]:
                        party = Party(name=one["name"], role=one["role"])
                        held[one["role"]] = held.get(one["role"], frozenset()) | {party}
                elif predicate["kind"] == "entity_in" and role in held:
                    kept = predicate["names"]
                    held[role] = frozenset(p for p in held[role] if p.name in kept)
            return held
    return {}


def _member_sides(state: Lowering, requirement_id: str) -> tuple[str, ...]:
    """The sides the rows of lowered requirement `requirement_id` hold member by member:
    a read's `across`, kept through a filter, a rank and a growth, less a side a filter
    keeps named members of, and the `axis` a keyed
    share or quotient answers per member. An aggregate sums every open side away but the
    one it states it totals by (`harness.plan.shapes.rules.sides_kept`), and any other
    step holds none.

    A share or quotient answers per member only where one of these sides is the place
    (`_member_key`). The kind of axis stands in for whether the question enumerates the
    side: a flow side is open whenever Search binds no party on it, so a question that
    never mentions donors reads every donor and means their total, while the place axis
    is open only when the question spans places. The draft holds no better signal, and
    a two-sided step over an open place axis is a shape admission refuses unkeyed, so
    keying it changes no plan admission takes. A question about each donor's own share
    is the case the rule reads as a total."""
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return ()
    match requirement["kind"]:
        case "dataset":
            return tuple(requirement.get("across") or ())
        case "filter" | "rank" | "growth":
            named = {
                one["role"]
                for predicate in requirement.get("predicates") or ()
                for one in predicate.get("members") or ()
            }
            sides = _member_sides(state, requirement["input_id"])
            return tuple(side for side in sides if side not in named)
        case "aggregate" if requirement.get("by") is not None:
            sides = _member_sides(state, requirement["input_id"])
            return tuple(side for side in sides if side == requirement["by"])
        case "quotient_of" | "share_of" if requirement.get("axis") is not None:
            return (requirement["axis"],)
    return ()


def _period_total(state: Lowering, step: Step, requirement_id: str) -> str:
    """Add the total of lowered requirement `requirement_id` across its members in each
    period, as `aggregate(of=...)` lowers it, for share `step`; its id."""
    total = free_id(state, f"{requirement_id}_total")
    add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": requirement_id,
            "reduction": "sum",
            "group_by": ["period"],
        },
        id_=total,
    )
    if requirement_id in state.periods:
        state.periods[total] = state.periods[requirement_id]
        state.latest[total] = state.latest[requirement_id]
    return total


def _rests_on(state: Lowering, requirement_id: str, read_id: str) -> bool:
    """Whether lowered requirement `requirement_id` is `read_id` or rests on it through
    steps that keep its rows' source: a filter, a rank and a growth."""
    if requirement_id == read_id:
        return True
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None or requirement["kind"] not in ("filter", "rank", "growth"):
        return False
    return _rests_on(state, requirement["input_id"], read_id)


def _spans_places(*sides: tuple[str, ...]) -> bool:
    """Whether any of `sides` (`_member_sides`) holds the place axis open."""
    return any(PLACE_WORD in held for held in sides)


def _member_key(step: Step, top: tuple[str, ...], bottom: tuple[str, ...]) -> dict[str, str] | None:
    """The key a share or quotient answers per member on, from the sides its numerator
    (`top`) and denominator (`bottom`) hold member by member (`_member_sides`), where
    one of them is the place (`_spans_places`): the numerator's one side matched to the
    denominator's one side, or, over a denominator holding none, each member over its
    one figure. A quotient matches any numerator side to a denominator read across
    `country` (`recipient`, `donor` or `country` over each country's figure); a share,
    being part of its whole, only the same side. `None` where no side is the place, the
    numerator holds no side or several, the denominator several, or a quotient's
    denominator side is a flow side."""
    if not _spans_places(top, bottom) or len(top) != 1 or len(bottom) > 1:
        return None
    (axis,) = top
    if step.how == "ratio":
        if not bottom:
            return {"axis": axis}
        return {"axis": axis, "denominator_axis": PLACE_WORD} if bottom == (PLACE_WORD,) else None
    if not bottom:
        return {"axis": axis, "denominator_scope": "pooled"}
    return {"axis": axis, "denominator_scope": "per_axis"} if bottom == top else None
