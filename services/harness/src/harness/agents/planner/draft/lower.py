"""Lowers a draft program to the `propose_plan` arguments."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, NamedTuple

from common.apis.scope_names import scope_axis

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
    holds_rates,
    input_id,
    keep_latest_years,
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
    requirement_inputs,
    rests_on_open_reads,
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
    divides_money,
    keeps_years,
    lower_read,
    newest_years,
    read_before_change,
    reads_total_beside,
    rests_on_yearly_share,
)
from harness.agents.planner.draft.model import (
    DECLINE_CODES,
    LATEST,
    NO_PARTY,
    PICK_OPS,
    PICKED_FIXES,
    PLACE_WORD,
    SECTOR,
    YEARS,
    Declined,
    Draft,
    DraftError,
    Op,
    Picked,
    Problem,
    Readings,
    Step,
    asks_served,
    check,
    inputs,
    share_over,
    year_of,
)
from harness.agents.planner.draft.paired_years import (
    with_latest_year_settled,
    with_own_newest_years,
    with_paired_years,
)
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINE_OPTION
from harness.pipeline.prices import measure_of
from harness.plan.checks.references import AnswerMode
from harness.plan.model.requirements import MAX_PLAN_REQUIREMENTS, UnsupportedOperation
from harness.plan.search.groups import is_country
from harness.plan.state.plan_slots import UNSTATED_REASON
from harness.plan.terms.parties import BREAKDOWN_WORDS, on_side
from harness.plan.terms.records import key_phrases


@dataclass(frozen=True)
class Lowered:
    """A draft's lowering: the `propose_plan` arguments, the site of each decision
    slot lowering wrote (`Site`), why it declines each ask no code explains, as
    `harness.plan.state.plan_slots.DECLINE_REASONS_SLOT` keeps it, and why each share
    answers no party apart (`Lowering.unkeyed`)."""

    proposal: Proposal
    sites: Mapping[str, Site]
    reasons: Mapping[int, str] = field(default_factory=dict)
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
    draft, consumers, copies = state.draft, state.consumers, state.copies
    if not state.problems:
        state.problems += _picks_not_used(state)
    if state.problems:
        raise DraftError(state.problems)
    answered: dict[int, list[str]] = {}
    for step in draft.steps:
        for ask in step.ask:
            # A read answers through the filters the server put after it.
            answered.setdefault(ask, []).append(
                state.outputs.get(step.id) or input_id(state, step.id)
            )
    read_ids = {step.id for step in draft.steps if step.op is Op.READ}
    computed = all(consumers.get(read) or read in state.outputs for read in read_ids)
    codes = {d.ask: _declined_as(d, readings) for d in draft.declined}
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
                "code": codes[d.ask][0],
                "ask_ref": d.ask,
            }
            for d in draft.declined
        ),
        removed_asks=tuple(sorted(set(draft.removed_asks))),
    )
    return Lowered(
        proposal=proposal,
        # A choice on a copied step is made on the step of the program it stands for.
        sites={
            slot: Site(site.edit, tuple(dict.fromkeys(copies.get(s, s) for s in site.steps)))
            for slot, site in state.sites.items()
        },
        reasons={ask: reason for ask, (_, reason) in codes.items() if reason is not None},
        unkeyed=state.unkeyed,
    )


def _declined_as(decline: Declined, readings: Readings) -> tuple[UnsupportedOperation, str | None]:
    """The code `decline` takes, and its reason where no code states it.

    What the entry's own answers say comes before the model's `why`: a code an
    `unsupported` answer earned, then why Search gave no series for a read the ask rests
    on, over a `why` in words or `unsupported_ask`, then the code and reason the plan being changed declines the ask under. The reason
    of a decline nothing explains claims no cause (`UNSTATED_REASON`): a code another ask
    earned is no reason for this one."""
    code = UnsupportedOperation(decline.why) if decline.why in DECLINE_CODES else None
    if code in readings.earned:
        return code, None
    gap = readings.gaps.get(decline.ask)
    if gap is not None and code in (None, UnsupportedOperation.UNSUPPORTED_ASK):
        return UnsupportedOperation.UNSUPPORTED_ASK, gap
    if (held := readings.declines.get(decline.ask)) is not None:
        return held, readings.decline_reasons.get(decline.ask)
    if code is not None:
        return code, None
    return UnsupportedOperation.UNSUPPORTED_ASK, UNSTATED_REASON


def unexplained_declines(draft: Draft, readings: Readings) -> tuple[int, ...]:
    """The asks `draft` declines for a reason no code states, less those the plan being
    changed declines already."""
    return tuple(
        decline.ask
        for decline in draft.declined
        if decline.ask not in readings.declines
        and _declined_as(decline, readings)[1] == UNSTATED_REASON
    )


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
    draft = without_removed(draft)
    check(draft)
    draft = _reads_feeding(Lowering.of(draft, readings))
    draft = with_latest_year_settled(draft, readings)
    draft, unpaired = with_paired_years(draft, readings)
    draft, copies = with_own_newest_years(draft, readings)
    state = _steps_lowered(draft, readings, copies)
    if state.divided:
        draft, each = _with_divisions(draft, state)
        state = _steps_lowered(draft, readings, copies | each)
        # A fix written for one member's division is none of the draft's step.
        state.problems = _said_once([replace(p, fix=()) for p in state.problems], each)
        if len(state.requirements) > MAX_PLAN_REQUIREMENTS:
            say = (
                f"dividing each party by its own figure takes more than {MAX_PLAN_REQUIREMENTS} "
                "steps here: read one party of the other side per division, or name fewer"
            )
            split = {
                each[step.id] for step in draft.steps if step.op is Op.SHARE_OF and step.id in each
            }
            state.problems += [
                Problem(step_id, "of", "shares_not_summed", say) for step_id in sorted(split)
            ]
    state.problems += uncovered + unpaired
    return state


def _steps_lowered(draft: Draft, readings: Readings, copies: Mapping[str, str]) -> Lowering:
    """Every step of `draft` lowered on `readings`, `copies` the step of the program each step
    the server added stands for."""
    state = Lowering.of(draft, readings)
    totals = _totals_beside(state)
    if totals:
        state = Lowering.of(_with_totals(state, totals), readings)
    origins = {total.id: step_id for step_id, total in totals.items()}
    state.copies = {
        **copies,
        **{total: copies.get(step_id, step_id) for total, step_id in origins.items()},
    }
    state.newest = newest_years(state)
    for step in state.draft.steps:
        _lower_step(state, step)
    for step in state.draft.steps:
        _sum_marked_years(state, step)
    _sums_read_by_member(state)
    state.problems = _said_once(state.problems, origins)
    return state


def _said_once(problems: Sequence[Problem], origins: Mapping[str, str]) -> list[Problem]:
    """`problems` in the draft's own steps, each once (`_in_draft_steps`)."""
    found = [_in_draft_steps(each, origins) for each in problems]
    return [each for i, each in enumerate(found) if each not in found[:i]]


def _with_divisions(draft: Draft, state: Lowering) -> tuple[Draft, dict[str, str]]:
    """`draft` with each division of `state.divided` made once for each member of its side, over
    that member's rows of both sides, and the step each added step stands for. A total under a
    division adds up the member's rows alone, so it is copied over them."""
    copies: dict[str, str] = {}
    steps: list[Step] = []

    def added(step: Step, stands_for: str, n: int, **update: Any) -> str:
        made = step.model_copy(
            update={"id": free_id(state, f"{stands_for}_{n}", also=copies), **update}
        )
        copies[made.id] = stands_for
        steps.append(made)
        return made.id

    def narrowed(ref: str, n: int, member: str, by: str | None) -> str:
        step = state.steps[ref]
        if step.op is Op.AGGREGATE and step.of is not None:
            return added(step, ref, n, of=narrowed(step.of, n, member, by), ask=())
        return added(Step(id=ref, op=Op.FILTER, of=ref, keep=(member,), by=by), ref, n)

    for step in draft.steps:
        if step.id not in state.divided or step.of is None or step.per is None:
            steps.append(step)
            continue
        side, matched, members = state.divided[step.id]
        by, other = (None if name == PLACE_WORD else name for name in (side, matched))
        for n, member in enumerate(members, start=1):
            of, per = narrowed(step.of, n, member, by), narrowed(step.per, n, member, other)
            added(step, step.id, n, of=of, per=per)
    read = {ref for step in steps for ref in inputs(step)}
    kept = [step for step in steps if step.ask or step.id in read]
    return draft.model_copy(update={"steps": tuple(kept)}), copies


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
        state = _lowering(draft, readings)
        return frozenset(state.copies.get(share, share) for share in state.one_total)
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
            or step.by in (None, NO_PARTY, SECTOR)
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
        if picked is None or step.id in state.copies:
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
    reduction = step.how or "sum"
    if (
        collapses
        and reduction == "sum"
        and not _shares_not_summed(state, step, state.steps[step.of])
        and holds_rates(state, read)
    ):
        # Yearly rates add up to no rate, so their years are averaged.
        reduction = "mean"
    add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": read,
            "reduction": reduction,
            "group_by": _group_by(state, step, collapses=collapses),
            **stated_side(state, read, step.by, without=without),
            **({"without": without} if without else {}),
        },
    )
    if collapses:
        one_span(state, step.id)


def _shares_not_summed(state: Lowering, step: Step, shares: Step) -> bool:
    """Whether `step` would add the yearly shares of `shares` into one figure, with the problem:
    a share over several years is the total of its part over the total of its whole. Shares
    whose every ask a change after them answers need no such total."""
    if not rests_on_yearly_share(state, shares):
        return False
    if step is shares and set(step.ask) <= change_asks(state, step):
        asks = " and ".join(str(ask) for ask in step.ask)
        mend = f"take ask {asks} off {_drafted_id(state, step)}, since the change after it answers"
    else:
        mend = (
            "total each side over the years with aggregate, then take the share of the two totals"
        )
    state.problems.append(
        Problem(
            step.id,
            "of",
            "shares_not_summed",
            f"yearly shares add up to no share: {mend}",
        )
    )
    return True


def _pools_years(state: Lowering, step: Step, *sides: str) -> bool:
    """Whether share `step` puts its years to one figure, by dividing the totals of its
    `sides`, as lowered, over the years: every ask it answers is marked across years, no step
    reads its yearly shares, and the user picked no average of them. A side held member by
    member keeps its years, since a total sums the members away."""
    return (
        state.marked(step.ask)
        and not state.consumers.get(step.id)
        and (step.picked is None or step.picked.years != "mean")
        and all((span := state.periods.get(side)) and span[0] != span[1] for side in sides)
        and not any(_member_sides(state, side) for side in sides)
        and divides_money(state, step)
    )


def _apart(
    state: Lowering, step: Step, part: str, whole: Mapping[str, frozenset[_Named]]
) -> dict[str, frozenset[_Named]]:
    """The parties `part` names, by role and read through a total over the years
    (`_under_total`), that share `step` gives a figure each, `whole` being those its whole names:
    several in one role, a group's members told apart (`_told_apart`), or one an ask lists.
    Parties are summed instead where the draft states it: a total by no party (`NO_PARTY`) or
    over their role, one that leaves a member of their side out, or a share_of over the role
    whose two sides name the same parties of it."""
    total = state.steps.get(part)
    if total is not None and total.op is Op.AGGREGATE and total.by == NO_PARTY:
        return {}
    summed = total.over if total is not None and total.op is Op.AGGREGATE else None
    lowered = next((r for r in state.requirements if r["id"] == part), {})
    gone = [one["role"] for one in lowered.get("without") or () if lowered.get("by") is None]

    def told(role: str, names: frozenset[_Named]) -> bool:
        if any(named.members for named in names) and len(names) == 1:
            return _told_apart(state, step, role, part, *whole_id)
        return len(names) > 1 or _listed(state, step, role)

    whole_id = [input_id(state, step.per)] if step.per is not None else []
    return {
        role: names
        for role, names in _named_parties(state, _under_total(state, part)).items()
        if told(role, names)
        and role != summed
        and not any(on_side(role, side) for side in gone)
        and not (_several(names) and step.over == role and whole.get(role) == names)
    }


def _several(names: Collection[_Named]) -> bool:
    """Whether `names` are several figures: several parties, or a group read by member."""
    return len(names) > 1 or any(named.members for named in names)


def _averaged(state: Lowering, side: str) -> bool:
    """Whether the rows of `side`, as lowered, are each party's average or peak."""
    lowered = next((r for r in state.requirements if r["id"] == side), {})
    if lowered.get("kind") == "filter":
        return _averaged(state, lowered["input_id"])
    return lowered.get("reduction", "sum") != "sum" and "entity" in lowered.get("group_by", ())


def _under_total(state: Lowering, side: str) -> str:
    """What `side`, as lowered, totals into one figure over years and parties, else `side`."""
    requirement = next((r for r in state.requirements if r["id"] == side), None)
    if requirement is None or requirement["kind"] != "aggregate" or requirement["group_by"]:
        return side
    return requirement["input_id"]


def _regroup(state: Lowering, side: str) -> None:
    """Have `side`, where it is one figure over years and parties, total each party apart."""
    if _under_total(state, side) != side:
        next(r for r in state.requirements if r["id"] == side)["group_by"] = ["entity"]


def _totals_years(state: Lowering, side: str) -> bool:
    """Whether `side`, as lowered, is a total over its years."""
    return any(
        r["id"] == side and r["kind"] == "aggregate" and "period" not in r["group_by"]
        for r in state.requirements
    )


def _years_total(state: Lowering, step: Step, side: str, group_by: Sequence[str] = ()) -> str:
    """Add the total of `side`, as lowered, over its years for share `step`; its id."""
    if step.picked is not None and step.picked.years is not None:
        state.used.add((step.id, "years"))
    total = free_id(state, f"{side}_years")
    body = {
        "kind": "aggregate",
        "input_id": side,
        "reduction": "sum",
        "group_by": list(group_by),
    }
    add(state, step, body, id_=total)
    one_span(state, total)
    return total


def _group_by(state: Lowering, step: Step, *, collapses: bool) -> list[str]:
    """What aggregate `step` groups its input by, where it puts its years to one figure
    (`collapses`) and where it keeps them."""
    assert step.of is not None
    group_by: list[str] = []
    # A total over the years that answers an ask keeps its parties' labels, and so does a
    # total a join reads, which matches its two sides' rows on them.
    labelled = (collapses and step.ask) or any(
        reader.op is Op.JOIN for reader in state.consumers.get(step.id, ())
    )
    if step.by not in (None, NO_PARTY, SECTOR) or (
        step.by is None and labelled and _one_party_per_side(state, step.of)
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
    if picked != "mean" and summed and _shares_not_summed(state, step, step):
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
    # Yearly rates add up to no rate, so their mean is the one way to put them to one figure.
    rates = holds_rates(state, step.id)
    if picked is not None and (picked == "mean" or not rates):
        state.used.add((step.id, "years"))
    reduction = "mean" if rates else picked or "sum"
    if not rates:
        state.sites[slot] = Site("years", (step.id,))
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
            "input_id": input_id(state, step.id),
            "reduction": reduction,
            "group_by": group_by,
            **(stated_side(state, step.id, step.by) if "entity" in group_by else {}),
            **({} if rates else {"decision_ids": [slot]}),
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
    matched = left_sides == right_sides and PLACE_WORD in left_sides
    _sides_read_whole(state, step, {"of": left_id, "with_": right_id}, pool=not matched)
    left = {"input_id": left_id}
    right = {"input_id": right_id}
    if step.how != "sum":
        add(state, step, {"kind": "comparison", "minuend": left, "subtrahend": right})
        one_span_when_collapsed(state, step)
        return
    slot = f"{step.id}_combine"
    program_slot = f"{state.copies.get(step.id, step.id)}_combine"
    picked = state.readings.picks.get(program_slot) or state.readings.picks.get("combine")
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
    by: Mapping[str, Sequence[str]] = MappingProxyType({}),
) -> None:
    """A `side_read_whole` problem for a step over two results that takes a read holding
    every member of a side nobody named as one of them, `inputs` each side's field and
    the requirement it reads as lowered: the read itself, or its years totalled per
    party (`same_years`). The side cannot say which member it takes, so admission
    refuses it (`harness.plan.shapes.roles.open_on_whole_side`). With `pool`, the fix totals each
    such read per period, once however many sides take it, and points the step at the
    total, keeping apart the one side `by` gives for that field, which a share answers one by
    one, and offers no fix where it gives several, which no one total keeps.
    Without it, a total answers another question than the step asks, so the
    problem names the members to read instead and offers no fix."""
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
                f"{said}, so {step.id} cannot pair their members; name the members the answer "
                "needs in each read, or keep one side open on one read only",
            )
        )
        return
    kept = {ref: by.get(name, ()) for name, ref in whole.items()}
    totals: dict[str, str] = {}
    for ref in dict.fromkeys(whole.values()):
        totals[ref] = free_id(state, f"{ref}_total", also=totals.values())
    fix = [
        {"id": total, "op": Op.AGGREGATE.value, "of": ref}
        | ({"by": kept[ref][0]} if kept[ref] else {})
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
            fix=tuple(fix) if all(len(sides) < 2 for sides in kept.values()) else (),
        )
    )


def _sums_read_by_member(state: Lowering) -> None:
    """A `sum_drops_members` problem for each sum of reads that differ only in what they
    count (`_one_measure_apart`) and that a later step takes member by member
    (`_member_reader`): the sum holds no member, and the fix is one read of what the
    reads count together. It takes the place of the sum's `side_read_whole` problem,
    whose total holds no member either."""
    sums = [step for step in state.steps.values() if _adds(step)]
    for step in sums:
        if any(_adds(consumer) for consumer in state.consumers.get(step.id, ())):
            # The sum this one is a side of names every read.
            continue
        counted = _one_measure_apart(state, state.reads_of(step.id))
        reader = _member_reader(state, step) if counted else None
        if reader is None:
            continue
        taker, side = reader
        under = {s.id for s in sums if set(state.reads_of(s.id)) <= set(state.reads_of(step.id))}
        state.problems = [
            p for p in state.problems if not (p.step in under and p.code == "side_read_whole")
        ]
        state.problems.append(
            Problem(
                step.id,
                "of",
                "sum_drops_members",
                f"{taker.id} needs each {side}, and the sum {step.id} keeps none apart: in "
                f"place of {', '.join(read.id for read in state.reads_of(step.id))} send one "
                f"read across {side}, over the same parties and years, for {taker.id} to "
                "take; its measure names "
                + " and ".join(f'"{label}"' for label in counted)
                + " together",
            )
        )


def _adds(step: Step) -> bool:
    return step.op is Op.COMPARE and step.how == "sum"


def _one_measure_apart(state: Lowering, reads: Sequence[Step]) -> tuple[str, ...]:
    """What each of `reads` counts, as its source words it, where the reads are of one
    source, measure, set of parties, open sides and years and each counts another thing,
    such as two sectors; empty otherwise."""
    alike: set[tuple[Any, ...]] = set()
    counted: list[str] = []
    for read in reads:
        reading = state.readings.readings.get(str(read.spec))
        source = reading.source if reading is not None else None
        period = state.periods.get(input_id(state, read.id))
        if source is None or period is None or not source.concept_label:
            return ()
        if source.provenance_ref is None or source.measure_label is None:
            return ()
        alike.add(
            (
                source.provenance_ref,
                source.measure_label.casefold(),
                frozenset((party.name, party.role) for party in state.parties.get(read.id, ())),
                frozenset(state.across.get(read.id, ())),
                period,
            )
        )
        counted.append(source.concept_label)
    return tuple(counted) if len(alike) == 1 and len(set(counted)) == len(counted) > 1 else ()


def _member_reader(state: Lowering, step: Step) -> tuple[Step, str] | None:
    """The step that takes the sum `step` member by member, itself or through filters and
    totals, with the side it takes: a ranking by a side every read under the sum holds
    open, each member's share of the whole, or its share of the sum itself. A share of
    another result totals the side it names in `over`, so it is none."""
    for consumer in state.consumers.get(step.id, ()):
        side = None
        match consumer.op:
            case Op.TOP_N:
                side = consumer.by
            case Op.SHARE_OF_TOTAL:
                side = consumer.over
            case Op.SHARE_OF if consumer.of is not None and consumer.per is not None:
                if state.reads_of(consumer.of) == state.reads_of(consumer.per):
                    side = consumer.over
            case Op.FILTER | Op.AGGREGATE:
                if (reader := _member_reader(state, consumer)) is not None:
                    return reader
        if side is not None and all(
            side in state.across.get(read.id, ()) for read in state.reads_of(step.id)
        ):
            return consumer, side
    return None


def _sector_sides(state: Lowering, step: Step, part: Step, of: str) -> tuple[str, str]:
    """Add the sides of `step`, each sector's share of the total of every sector: those of `part`,
    lowered as `of`, which is a total by sector or the read to total by sector."""
    if part.op is Op.READ:
        source, reduction, kept, without = of, "sum", ["period"], {}
        added = [(of := free_id(state, f"{step.id}_sectors"), ["period", "breakdown"])]
    else:
        # The by-sector total's input summed over its sectors, in the periods the part keeps.
        lowered = next(r for r in state.requirements if r["id"] == part.id)
        source, reduction, added = lowered["input_id"], lowered["reduction"], []
        kept = [column for column in lowered["group_by"] if column != "breakdown"]
        without = {"without": lowered["without"]} if "without" in lowered else {}
    whole_id = free_id(state, f"{step.id}_whole")
    for id_, group_by in (*added, (whole_id, kept)):
        body = {"kind": "aggregate", "input_id": source, "reduction": reduction, **without}
        add(state, step, body | {"group_by": group_by}, id_=id_)
    return of, whole_id


def _lower_share_of_total(state: Lowering, step: Step) -> None:
    """Each member's share of the whole of side `over`: a pooled share over a read
    holding that side open, else a share of the total Search reads for the part's whole."""
    assert step.of is not None and step.over is not None
    part = state.steps[step.of]
    of = input_id(state, step.of)
    if step.over == SECTOR and (by_sector(part) or part.op is Op.READ):
        sides = _sector_sides(state, step, part, of)
        sides = _over_ranked_years(state, step, *sides, axis=SECTOR) or sides
        add_pooled_share(state, step, *sides, axis=SECTOR)
        return
    if open_upstream(state, part, step.over):
        sides = _over_ranked_years(state, step, of, of, axis=step.over) or (of, of)
        add_pooled_share(state, step, *sides, axis=step.over)
        return
    # The whole holds every side the part does but the one it totals across.
    kept = {
        side: side if side != step.over and _several(names) else None
        for side, names in _apart(state, step, of, {}).items()
    }
    pools = _pools_years(state, step, of)
    if kept and not pools and (why := _put_together(state, step, of)) is not None:
        state.unkeyed[step.id], kept = dict.fromkeys(kept, why), {}
    matched = any(kept.values())
    if kept:
        _regroup(state, of)
    # The read the whole is counted from, and the total of it that `of` may name.
    total = None
    if part.op is Op.AGGREGATE and part.of is not None and part.how in (None, "sum"):
        total = next((r for r in state.requirements if r["id"] == part.id), None)
        if (
            total is not None
            and "breakdown" not in total["group_by"]
            and ("entity" not in total["group_by"] or _one_party_per_side(state, part.of) or kept)
        ):
            part = state.steps[part.of]
    if part.op is not Op.READ:
        state.problems.append(
            Problem(
                step.id,
                "of",
                "whole_needs_read",
                "share_of_total takes a read or a total of one, or an aggregate by sector over "
                "sector; "
                "for a share of another step's total, use share_of with how=share",
            )
        )
        return
    # The read itself, which `of` may name through the filters after it.
    lowered = next((r for r in state.requirements if r["id"] == part.id), None)
    if lowered is None:
        # The read did not lower; its own problem says why.
        return
    group_by = None if total is None else [c for c in total["group_by"] if c == "period"]
    if total is None and pools:
        of, group_by = _years_total(state, step, of, ["entity"] if kept else []), []
    if group_by is not None and matched:
        group_by = ["entity", *group_by]
    whole_id = free_id(state, f"{part.id}_whole")
    add(
        state,
        step,
        {
            "kind": "dataset",
            "measure": lowered["measure"],
            "period": dict(lowered["period"]),
            **({"period_end_open": True} if lowered.get("period_end_open") else {}),
            "whole_of": {"part": part.id, "axis": scope_axis(step.over)},
        },
        id_=whole_id,
    )
    # The whole is read over the part's own years, so both sides move together.
    read_id = input_id(state, part.id)
    if (last := state.counted.get(read_id)) is not None:
        whole_id = keep_latest_years(state, step, whole_id, last, latest=state.latest[read_id])
    if group_by is not None:
        span = state.periods.get(of)
        whole_id = _years_total(state, step, whole_id, group_by)
        if span is not None:
            state.periods[whole_id] = span
    if matched:
        kept = _less_lone(state, of, kept)
    if _mixed(kept):
        say = f"{_MIXED}; share_of over a read of the whole can hold both"
        state.problems.append(Problem(step.id, "of", "shares_not_summed", say))
        return
    _add_division(state, step, of, whole_id, kept)
    one_span_when_collapsed(state, step)


def _lower_share_of(state: Lowering, step: Step) -> None:
    assert step.of is not None and step.per is not None
    part, whole = same_years(
        state,
        step,
        bodies_totalled(state, input_id(state, step.of)),
        bodies_totalled(state, input_id(state, step.per)),
    )
    within = _part_of_whole(state, step)
    kept, lost = _sides_kept(state, step, part, whole, within=within)
    if lost:
        state.problems.append(Problem(step.id, "of", "shares_not_summed", "; ".join(lost)))
        return
    if _mixed(kept):
        if _divide_each(state, step, part, kept):
            return
        kept = _less_lone(state, part, kept)
        if _mixed(kept):
            state.problems.append(Problem(step.id, "of", "shares_not_summed", _MIXED))
            return
    matched = any(kept.values())
    ranked = any(each.op is Op.TOP_N for each in read_before_change(state, step))
    if matched and len(kept) > 1 and ranked:
        why = "a ranking by one side would add up shares of different totals"
        state.problems.append(Problem(step.id, "of", "shares_not_summed", why))
        return
    tops, bottoms = _member_sides(state, part), _member_sides(state, whole)
    if _pools_years(state, step, part, whole):
        part = _years_total(state, step, part, ["entity"] if kept else [])
        whole = _years_total(state, step, whole, ["entity"] if matched else [])
    elif (
        within
        and not {*kept} <= {*tops, SECTOR}
        and (why := _put_together(state, step, part, whole)) is not None
    ):
        state.unkeyed[step.id], kept, matched = dict.fromkeys(kept, why), {}, False
    if kept:
        _regroup(state, part)
    if matched:
        _regroup(state, whole)
    if state.unkeyed.get(step.id) and (kept or _totals_years(state, part)):
        why = " and ".join(state.unkeyed[step.id].values())
        state.problems.append(Problem(step.id, "of", "shares_not_summed", why))
        return
    if kept and not matched and _rests_on(state, part, whole) and part != whole:
        # A result resting on a read, such as its ranking, over that read's total.
        whole = _period_total(state, step, whole)
    elif {*tops} - {*kept} or {*bottoms} - {*kept.values()} - ({*tops} if part == whole else {*()}):
        scope_not_taken(state, step)
        _sides_read_whole(
            state,
            step,
            {"of": part, "per": whole},
            # An answer per place is no total of them.
            pool=not tops or PLACE_WORD not in (*tops, *bottoms),
            by={"of": [*kept], "per": [other for other in kept.values() if other]},
        )
    _add_division(state, step, part, whole, kept)
    one_span_when_collapsed(state, step)


def _add_division(
    state: Lowering, step: Step, part: str, whole: str, kept: Mapping[str, str | None]
) -> None:
    """Add `step`, `part` divided by `whole`, with a figure for each member of the sides `kept`:
    each over its own of `whole` where the sides are matched, else over its one figure."""
    matched = tuple(other for other in kept.values() if other is not None)
    over = share_over(step) if step.op is Op.SHARE_OF else {}
    if kept and not matched and step.how != "ratio":
        [first, *others] = kept
        sides = None if others else _over_ranked_years(state, step, part, whole, axis=first)
        # The card states the one total as a choice.
        add_pooled_share(state, step, *(sides or (part, whole)), axis=_key(kept), over=over)
        return
    scope_not_taken(state, step)
    keys: dict[str, Any] = {"axis": _key(kept)} if kept else {}
    if matched:
        share = step.how != "ratio"
        keys |= {"denominator_scope": "per_axis"} if share else {}
        # A share's `axis` names the side of both results where they name it alike.
        if not share or matched != tuple(kept):
            keys["denominator_axis"] = _key(matched)
    body = {
        "kind": "quotient_of" if step.how == "ratio" else "share_of",
        "numerator": {"input_id": part},
        "denominator": {"input_id": whole},
    }
    add(state, step, body | keys | over)


def _key(sides: Collection[str]) -> str | list[str]:
    """`sides` as a plan states the key of a division (`KeyPhrases`)."""
    return next(iter(sides)) if len(sides) == 1 else list(sides)


def _reads_places(state: Lowering, ref: str | None) -> bool | None:
    """Whether the reads under step `ref` are of places in no role, as GDP is, and not of the
    parties of a flow; `None` where they are of both or say neither."""
    reads = state.reads_of(ref or "")
    sides = {party.role or PLACE_WORD for r in reads for party in state.parties.get(r.id, ())}
    sides |= {side for r in reads for side in state.across.get(r.id, ()) if side != SECTOR}
    kinds = {side == PLACE_WORD for side in sides}
    return kinds.pop() if len(kinds) == 1 else None


# The members of a dataset's definition that say whose figures it holds, and not what they count.
_WHOSE = frozenset({"roles", "open_roles", "party_totals"})


def _one_measure(state: Lowering, step: Step) -> bool:
    """Whether the two results of division `step` are known to count one thing: the definitions
    their reads were served by differ in parties, years and prices alone."""
    reads = [read for ref in (step.of, step.per) for read in state.reads_of(ref or "")]
    readings = [state.readings.readings.get(str(read.spec)) for read in reads]
    first, *others = [
        {name: value for name, value in (measure or {}).items() if name not in _WHOSE}
        for reading in readings
        for measure in [measure_of(reading.source.identity) if reading and reading.source else None]
    ] or [{}]
    return bool(first) and all(other == first for other in others)


def _part_of_whole(state: Lowering, step: Step) -> bool:
    """Whether division `step` may be a part over the whole that holds it: a percentage, unless
    one side is read of places and the other of a flow, as aid over GDP is, whose percentage is
    a ratio in another unit."""
    kinds = {_reads_places(state, step.of), _reads_places(state, step.per)}
    return step.how != "ratio" and kinds != {True, False}


def _sides_kept(
    state: Lowering, step: Step, part: str, whole: str, *, within: bool
) -> tuple[dict[str, str | None], list[str]]:
    """The sides division `step` answers member by member, each with the side of `whole` its
    members divide by their own figure on, or `None` where `whole` is one figure; and why the
    two results cannot be divided, where they hold parties no pair is sure for (`_paired`).

    A side of `part` is kept where it holds several members and the draft or the ask tells them
    apart: several parties named one by one, unless the draft adds them up (`_apart`), and a
    side open or read as a group's members where a total states it or an ask lists it
    (`_told_apart`), or where it is the place or is paired with it. How many years the sides
    hold takes no part."""
    sectors = by_sector(state.steps[step.of or ""])
    same = state.reads_of(step.per or "") == state.reads_of(step.of or "")
    if sectors and same and within:
        return {SECTOR: None}, []
    one = _rests_on(state, part, whole) or (same and not sides_held(state, whole))
    one = one and within
    tops, bottoms = _member_sides(state, part), () if one else _member_sides(state, whole)
    named = _named_parties(state, _under_total(state, whole))
    apart = _apart(state, step, part, named)
    held = _named_parties(state, _under_total(state, part))
    if not held and not tops:
        held = _parties_read(state, step.of)
    parts = held | dict.fromkeys(side for side in tops if side not in held)
    listed = [side for side in parts if _listed(state, step, side)]
    one_measure = _one_measure(state, step)
    pairs: dict[str, str] = {}
    lost: list[str] = []
    for other, names in (named | dict.fromkeys(bottoms)).items():
        # The whole adds up the side it is stated over, and each side of a read `part` is of.
        if other == step.over or (one and other in held and held[other] < (names or set())):
            continue
        side, why = _paired(
            parts,
            other,
            names,
            step=step,
            listed=listed,
            one_measure=one_measure,
            country=_is_one_country(state, step.per, names),
        )
        if side is not None:
            pairs[side] = other
        if why is not None:
            lost.append(why)
    if within and apart and any(_averaged(state, each) for each in (part, whole)):
        lost.append("an average is no part or whole of a share")
    kept: dict[str, str | None] = {}
    lone = len(tops) == 1
    for side in dict.fromkeys([*tops, *apart, *pairs]):
        other = pairs.get(side)
        placed = other is not None and other != side
        if side in tops:
            told = placed or (side == PLACE_WORD and lone) or _told_apart(state, step, side, part)
            told = told and (other is not None or not bottoms)
        else:
            told = side in apart or (placed and not _several(held[side]))
        if told and (other is None or other in bottoms or _several(named[other])):
            kept[side] = other
        elif side in apart:
            kept[side] = None
        elif other is not None and other in named and held.get(side) != named[other]:
            lost.append(f"{step.per} holds more places than {step.of} adds up; read the same ones")
        if placed and side == step.over:
            lost.append(f"over={side} adds up what each {side} is divided by; leave over out")
    return kept, lost


def _parties_read(state: Lowering, ref: str | None) -> dict[str, frozenset[_Named]]:
    """The parties the reads under step `ref` name, by role, whatever is added up after them."""
    found: dict[str, frozenset[_Named]] = {}
    for read in state.reads_of(ref or ""):
        for side, names in _named_parties(state, input_id(state, read.id)).items():
            found[side] = found.get(side, frozenset()) | names
    return found


def _is_one_country(state: Lowering, ref: str | None, names: frozenset[_Named] | None) -> bool:
    """Whether `names` is one party that the reads under step `ref` resolve to a country."""
    if names is None or len(names) != 1:
        return False
    [party] = names
    readings = [state.readings.readings.get(str(read.spec)) for read in state.reads_of(ref or "")]
    sources = [reading.source for reading in readings if reading and reading.source]
    refs = {e.ref for source in sources for e in source.entities if e.label == party.name}
    return bool(refs) and all(is_country(ref) for ref in refs)


def _paired(
    parts: Mapping[str, frozenset[_Named] | None],
    other: str,
    names: frozenset[_Named] | None,
    *,
    step: Step,
    listed: Collection[str],
    one_measure: bool,
    country: bool,
) -> tuple[str | None, str | None]:
    """The one of `parts`, the sides the part of division `step` holds, whose members each have
    their own figure on side `other` of its whole, or why it is not sure which figure divides
    them. `None` for a side's parties is every member of it, and neither answer is one figure
    or a total to state. An ask lists each member of the sides `listed`, and `country` says
    `names` is known to be one country and no set's total.

    A side pairs with the same side where both hold the same parties, and with the places of a
    result in no role, as GDP is, where those hold each of its parties: a figure of another
    country is no part of a country's. A whole of other parties that counts what the part does
    (`_one_measure`) is one figure, each party's own being the part itself: the one party it
    holds, or the total of the parties around the part's, of a group or of every country. Any
    other is refused, since it may be meant as that total or as each party's own."""
    if other not in parts:
        return _placed(parts, other, names, step=step, listed=listed)
    ours = parts[other]
    if ours == names:
        return other, None
    lone = names is not None and not _several(names)
    around = ours is not None and (names is None or ours < names)
    group = any(named.members for named in names or ())
    if one_measure and (lone or around or group):
        return None, None
    # Every party of a flow side adds up to a whole, and a lone party `part` does not hold is one
    # figure, whatever they count. A group or every party may hold a country, and never a total.
    unlisted = ours is None or any(named.members for named in ours)
    among = bool((names or set()) & (ours or set())) or (unlisted and country)
    if (names is None and other != PLACE_WORD) or (lone and not among):
        return None, None
    each = f"read both for the same {other} parties for each one's own figure"
    if lone:
        return None, f"{step.per} holds one {other} party alone: {each}"
    return None, (
        f"{step.per} holds other {other} parties than {step.of}: total {step.per} first to divide "
        f"by them all together, or, where it is another measure, {each}"
    )


def _placed(
    parts: Mapping[str, frozenset[_Named] | None],
    other: str,
    names: frozenset[_Named] | None,
    *,
    step: Step,
    listed: Collection[str],
) -> tuple[str | None, str | None]:
    """`_paired` for the parties of a flow beside places in no role. Every country pairs with
    every party of the one side the part holds, or of the receiving side an ask lists: a donor
    listed beside a named recipient leaves open whose figure is meant."""
    sides = [side for side in parts if (side == PLACE_WORD) != (other == PLACE_WORD)]
    if names is None and other == PLACE_WORD:
        for side in sides:
            receives = side in listed and on_side(side, "recipient")
            if parts[side] is None and (len(sides) == 1 or receives):
                return side, None
        why = f"{step.per} reads every country, and {step.of} does not say whose figure divides it"
        return None, f"{why}: {_whose(parts, sides, step)}"
    names = names or frozenset()
    fits = [side for side in sides if (parts[side] or frozenset()) & names]
    if len(fits) == 1 and (parts[fits[0]] or frozenset()) <= names:
        return fits[0], None
    if other != PLACE_WORD or not (fits or _several(names)):
        return None, None
    if len(fits) > 1:
        why = f"{step.per} holds places on the {' and '.join(fits)} sides of {step.of}"
        return None, f"{why}: {_whose(parts, fits, step)}"
    return None, (
        f"{step.of} and {step.per} are not of the same places: read or filter both to the same ones"
    )


def _whose(
    parts: Mapping[str, frozenset[_Named] | None], sides: Collection[str], step: Step
) -> str:
    """What settles which of `sides` the places of `step`'s whole are, each a draft `_placed`
    pairs: a side read whole kept alone, or the places a named one holds. The receiving side is
    first, whose country an amount of aid or debt is set against."""
    ways: list[str] = []
    for side in sorted(sides, key=lambda side: not on_side(side, "recipient")):
        names = parts[side]
        if names is None:
            ways.append(f"total {step.of} by={side} for each {side}'s own")
        elif any(named.members for named in names):
            ways.append(f"read {step.per} for the members of the same {side} group")
        else:
            ways.append(f"filter {step.per} to the {side} parties of {step.of}")
    return ", or ".join(ways)


_MIXED = (
    "one division gives every party it keeps its own figure of per, or all of them one figure: "
    "add up the parties of one side first, or read one party of it per division"
)


def _mixed(kept: Mapping[str, str | None]) -> bool:
    """Whether one division cannot hold the sides `kept`, some matched and some not."""
    return len({other is None for other in kept.values()}) > 1


def _less_lone(state: Lowering, part: str, kept: Mapping[str, str | None]) -> dict[str, str | None]:
    """`kept` without the unmatched sides of one party, whose figure the others' keys give."""
    named = _named_parties(state, _under_total(state, part))
    return {
        side: other
        for side, other in kept.items()
        if other is not None or _several(named.get(side, ())) or side not in named
    }


def _divide_each(state: Lowering, step: Step, part: str, kept: Mapping[str, str | None]) -> bool:
    """Have `step` lowered again as one division for each member of the one side it matches
    (`_with_divisions`), where it can be: no step reads it, and its members are named."""
    names = _named_parties(state, _under_total(state, part))
    [side, *others] = [side for side, other in kept.items() if other is not None]
    members = {named.name for named in names.get(side, ()) if not named.members}
    apart = members and len(members) == len(names.get(side, ()))
    if others or state.consumers.get(step.id) or not apart:
        return False
    parties = [p.name for ps in state.parties.values() for p in ps if p.name in members]
    ordered = tuple(dict.fromkeys([*parties, *sorted(members)]))
    state.divided[step.id] = side, kept[side] or side, ordered
    return True


def _put_together(state: Lowering, step: Step, *sides: str) -> str | None:
    """What puts the shares of `step`, taken party by party, together into one figure, in the
    draft's words: an aggregate after it, or, where a side keeps several years, a ranking or an ask
    marked across years (`_sum_marked_years`). A change compares two of the share's years and adds
    none, so a ranking or a marked ask after one puts none together (`read_before_change`).
    `None` where nothing does."""
    yearly = (step, *read_before_change(state, step))
    if feeds(state, step, Op.AGGREGATE):
        named = [_drafted_id(state, reader) for reader in yearly if reader.op is Op.AGGREGATE]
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
        return f"{_drafted_id(state, ranked[0])} puts its yearly shares together"
    if not marked:
        return None
    reader, ask = marked[0]
    why = f"ask {ask}, across years, puts its yearly shares together"
    if len(marked) == 1 and any(ask in s.ask for s in state.draft.steps if s.id != reader.id):
        why += f"; take ask {ask} off {_drafted_id(state, reader)}"
    return why


def _drafted_id(state: Lowering, step: Step) -> str:
    """The id of the step the draft states, which `step` may be the server's copy of."""
    return state.copies.get(step.id, step.id)


def _told_apart(state: Lowering, step: Step, role: str, *sides: str) -> bool:
    """Whether something states that division `step` answers each member of `role`: an ask it
    reaches, by listing it (`Ask.by`), or the program, by totalling each of `sides` by it."""
    return _listed(state, step, role) or all(_totalled_by(state, side, role) for side in sides)


def _listed(state: Lowering, step: Step, role: str) -> bool:
    """Whether an ask `step` reaches lists each member of `role` (`Ask.by`)."""
    asks = state.readings.asks
    reached = [asks[n] for n in state.asks_reached(step) if n < len(asks)]
    return any(on_side(role, word) for ask in reached for word in ask.by)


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


class _Named(NamedTuple):
    """A party a read names, in whatever role, and whether it is a group read by member."""

    name: str
    members: bool


def _named_parties(state: Lowering, requirement_id: str) -> dict[str, frozenset[_Named]]:
    """The parties the rows of lowered requirement `requirement_id` hold one by one, by
    the role a read names them in, `PLACE_WORD` for a place in no role: a read's own, less
    those a filter leaves out, kept through an aggregate summing by `entity`. An aggregate
    sums away each side it leaves a member out of but the one it totals by, whose others it
    keeps, and one without `entity` sums them all into one figure. Any other step holds none
    here."""
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return {}
    match requirement["kind"]:
        case "dataset":
            named: dict[str, frozenset[_Named]] = {}
            for party in state.parties.get(requirement_id, ()):
                role = party.role or PLACE_WORD
                named[role] = named.get(role, frozenset()) | {_Named(party.name, party.members)}
            return named
        case "aggregate" if "entity" in requirement["group_by"]:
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
        case "filter" | "rank":
            held = _named_parties(state, requirement["input_id"])
            for predicate in requirement.get("predicates") or ():
                role = predicate.get("role") or PLACE_WORD
                if predicate["kind"] == "member_in":
                    kept = {
                        (one["role"], _Named(one["name"], members=False))
                        for one in predicate["members"]
                    }
                    for side in {side for side, _ in kept}:
                        names = frozenset(party for on, party in kept if on == side)
                        held[side] = held.get(side, names) & names
                elif predicate["kind"] == "entity_in" and role in held:
                    kept = predicate["names"]
                    held[role] = frozenset(party for party in held[role] if party.name in kept)
            return held
    return {}


def _member_sides(state: Lowering, requirement_id: str) -> tuple[str, ...]:
    """The sides the rows of lowered requirement `requirement_id` hold member by member:
    a read's `across`, kept through a filter, a rank and a growth, less a side a filter
    keeps named members of, and the `axis` a keyed
    share or quotient answers per member. An aggregate sums every open side away but the
    one it states it totals by (`harness.plan.shapes.rules.sides_kept`), and any other
    step holds none.

    A share or quotient answers per member of one of these sides on its own only where it is
    the place (`_sides_kept`). The kind of axis stands in for whether the question enumerates the
    side: a flow side is open whenever Search binds no party on it, so a question that
    never mentions donors reads every donor and means their total, while the place axis
    is open only when the question spans places. The draft holds no better signal, and
    a two-sided step over an open place axis is a shape admission refuses unkeyed, so
    keying it changes no plan admission takes. An ask that lists a flow side says it
    enumerates it."""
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
            return key_phrases(requirement["axis"])
    return ()


def _over_ranked_years(
    state: Lowering, step: Step, part: str, whole: str, *, axis: str
) -> tuple[str, str] | None:
    """The sides of share `step`, of the members of `part` in one total `whole`, where one ranking
    alone reads it and puts several years to one figure: each member's total over those years, and
    the total of `whole` over them. `None` for any other share, whose yearly figures stay."""
    span, latest = state.periods.get(part), state.latest.get(part)
    top, *others = state.consumers.get(step.id, ()) or (step,)
    if (
        top.op is not Op.TOP_N
        or others
        or step.ask
        or top.per_period
        or top.by not in (None, axis)
        or span is None
        or latest is None
        or state.periods.get(whole) != span
        or (step.picked is not None and step.picked.scope == "per_axis")
    ):
        return None
    if top.last is not None:
        years = (max(span[0], latest - top.last + 1), latest)
    elif state.counted.get(part) is not None and (top.from_ or top.to):
        return None
    elif top.from_ is None and top.to is None:
        years = span if state.marked(top.ask) else (latest, latest)
    elif any(LATEST.match(year or "") for year in (top.from_, top.to)):
        # A year counted back to on its own is the ranking's to hold.
        return None
    else:
        start = year_of(top.from_ or top.to or "", latest=latest)
        end = year_of(top.to or "latest", latest=latest)
        if start is None or end is None:
            return None
        years = (start, end)
    if years[0] >= years[1]:
        return None

    def kept(side: str) -> str:
        if (top.from_, top.to, top.last) == (None, None, None):
            return side
        if top.last is not None and rests_on_open_reads(state, step.id):
            return keep_latest_years(state, step, side, top.last, latest=latest)
        held = free_id(state, f"{side}_years")
        predicates = [{"kind": "period_threshold", "op": "gte", "year": years[0]}]
        if top.to is not None or top.last is not None:
            predicates.append({"kind": "period_threshold", "op": "lte", "year": years[1]})
        body = {"kind": "filter", "input_id": side, "predicates": predicates}
        add(state, step, body, id_=held)
        return held

    held = kept(part)
    total = _years_total(state, step, held if whole == part else kept(whole))
    each = free_id(state, f"{step.id}_each")
    # An aggregate sums an open side away, so a ranking of every member totals each one.
    body = {
        "kind": "rank",
        "input_id": held,
        "direction": "highest_first",
        "among": "population",
        "axis": axis,
        "reduction": "sum",
    }
    add(state, step, body, id_=each)
    state.ranked.add(step.id)
    return each, total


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
    if requirement_id in state.counted:
        state.counted[total] = state.counted[requirement_id]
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
