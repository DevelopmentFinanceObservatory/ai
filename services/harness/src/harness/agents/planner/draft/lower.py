"""Lowers a draft program to the `propose_plan` arguments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from harness.agents.planner.draft.lower_ops import (
    Site,
    _add,
    _add_pooled_share,
    _by_sector,
    _default_decision,
    _derived_breakdown,
    _free_id,
    _input_id,
    _lower_change_over,
    _lower_filter,
    _lower_top_n,
    _Lowering,
    _one_span,
    _one_span_when_collapsed,
    _open_upstream,
    _quotient_keys,
    _requirement_inputs,
    _same_years,
    _scope_not_taken,
    _shown_apart,
)
from harness.agents.planner.draft.lower_reads import _collapses_years, _lower_read
from harness.agents.planner.draft.model import (
    _DECLINE_CODES,
    _SECTOR,
    PICK_OPS,
    PICKED_FIXES,
    Draft,
    DraftError,
    Op,
    Picked,
    Problem,
    Readings,
    Step,
    _check,
    _inputs,
)
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINE_OPTION
from harness.plan.checks.references import AnswerMode
from harness.plan.model.requirements import UnsupportedOperation


@dataclass(frozen=True)
class Lowered:
    """A draft's lowering: the `propose_plan` arguments, and the site of each decision
    slot lowering wrote (`Site`)."""

    proposal: Proposal
    sites: Mapping[str, Site]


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
                state.outputs.get(step.id) or _input_id(state, step.id)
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
                if d.why in _DECLINE_CODES
                else UnsupportedOperation.NO_OPERATION_COVERS,
                "ask_ref": d.ask,
            }
            for d in draft.declined
        ),
        removed_asks=tuple(sorted(set(draft.removed_asks))),
    )
    return Lowered(proposal=proposal, sites=dict(state.sites))


def _lowering(draft: Draft, readings: Readings) -> _Lowering:
    """Every step of `draft` lowered on `readings`, with the problems found, which
    `lowered` raises."""
    _check(draft)
    uncovered = _declines_cover(draft, readings)
    draft = _without_removed(draft)
    steps = _check(draft)
    consumers: dict[str, list[Step]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(_inputs(step)):
            consumers.setdefault(ref, []).append(step)
    state = _Lowering(draft=draft, readings=readings, steps=steps, consumers=consumers)
    state.problems += uncovered
    for step in draft.steps:
        _lower_step(state, step)
    for step in draft.steps:
        _sum_marked_years(state, step)
    return state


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
    of one total, which hold no picked share denominator (`_scope_not_taken`); empty
    where the draft is malformed, whose problems lowering reports."""
    try:
        return frozenset(_lowering(draft, readings).one_total)
    except DraftError:
        return frozenset()


# The picks of `Picked`, by field, in words for a problem naming one.
_PICK_NAMES = {"n": "count", "years": "sum or mean of the years", "scope": "share denominator"}


def _picks_not_used(state: _Lowering) -> list[Problem]:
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


def _without_removed(draft: Draft) -> Draft:
    """`draft` without the steps that answer only asks the user's change removed, nor
    the steps only those read, and with the removed asks struck from every step left.
    A step a kept step reads is kept, whatever asks it answered."""
    removed = set(draft.removed_asks)
    if not removed:
        return draft
    consumers: dict[str, list[str]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(_inputs(step)):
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


def _lower_step(state: _Lowering, step: Step) -> None:
    match step.op:
        case Op.READ:
            _lower_read(state, step)
        case Op.AGGREGATE:
            _lower_aggregate(state, step)
        case Op.TOP_N:
            _lower_top_n(state, step)
        case Op.SHARE_OF_TOTAL:
            _lower_share_of_total(state, step)
        case Op.SHARE_OF:
            _lower_share_of(state, step)
        case Op.CHANGE_OVER:
            _lower_change_over(state, step)
        case Op.COMPARE:
            _lower_compare(state, step)
        case Op.JOIN:
            assert step.of is not None
            assert step.with_ is not None
            _add(
                state,
                step,
                {
                    "kind": "join",
                    "left_id": _input_id(state, step.of),
                    "right_id": _input_id(state, step.with_),
                },
            )
        case Op.FILTER:
            _lower_filter(state, step)


def _lower_aggregate(state: _Lowering, step: Step) -> None:
    assert step.of is not None
    group_by: list[str] = []
    collapses = _collapses_years(state, step)
    # A total over the years that answers an ask keeps its parties' labels.
    if (step.by is not None and step.by != _SECTOR) or (
        step.by is None and collapses and step.ask and _one_party_per_side(state, step.of)
    ):
        group_by.append("entity")
    if not collapses:
        group_by.append("period")
    if step.by == _SECTOR:
        group_by.append("breakdown")
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": _input_id(state, step.of),
            "reduction": step.how or "sum",
            "group_by": group_by,
        },
    )
    if collapses:
        _one_span(state, step.id)


def _one_party_per_side(state: _Lowering, step_id: str) -> bool:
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
            or _derived_breakdown(state, read) is not None
        ):
            return False
    return bool(reads)


def _keeps_roles(state: _Lowering, requirement_id: str) -> bool:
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
        pending += _requirement_inputs(requirement)
    return True


def _sum_marked_years(state: _Lowering, step: Step) -> None:
    """Total the years of a step whose asks are all marked across years and whose
    result still spans several: an aggregate summing each party's years, which
    answers those asks in the step's place, with the sum shown on the card as a
    default the user can change to an average, or the user's pick of the two
    (`Step.picked`). A ranking sums its own years, and a
    result over a side read member by member is left as it is: summing would also
    sum that side away."""
    if not step.ask or step.op is Op.TOP_N or not state.marked(step.ask):
        return
    span = state.periods.get(step.id)
    if span is None or span[0] == span[1]:
        return
    reads = state.reads_of(step.id)
    if any(state.across.get(read.id) for read in reads):
        return
    total = _free_id(state, f"{step.id}_total")
    slot = f"{total}_years"
    named = all(state.parties.get(read.id) for read in reads) and _keeps_roles(state, step.id)
    picked = step.picked.years if step.picked is not None else None
    if picked is not None:
        state.used.add((step.id, "years"))
    state.sites[slot] = Site("years", (step.id,))
    reduction = picked or "sum"
    state.decisions.append(
        _default_decision(
            slot,
            description="How the years are put to one figure.",
            options=["sum", "mean"],
            chosen=reduction,
            picked=picked,
            rationale="The ask puts several years to one figure and names no way.",
            fixes=[PICKED_FIXES["years"]],
        )
    )
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": step.id,
            "reduction": reduction,
            "group_by": ["entity"] if named else [],
            "decision_ids": [slot],
        },
        id_=total,
    )
    _one_span(state, total)
    state.outputs[step.id] = total


def _lower_compare(state: _Lowering, step: Step) -> None:
    assert step.of is not None and step.with_ is not None
    left_id, right_id = _same_years(
        state, step, _input_id(state, step.of), _input_id(state, step.with_)
    )
    _sides_read_whole(state, step, {"of": left_id, "with_": right_id})
    left = {"input_id": left_id}
    right = {"input_id": right_id}
    if step.how != "sum":
        _add(state, step, {"kind": "comparison", "minuend": left, "subtrahend": right})
        _one_span_when_collapsed(state, step)
        return
    slot = f"{step.id}_combine"
    picked = state.readings.picks.get(slot) or state.readings.picks.get("combine")
    if picked is not None and picked != COMBINE_OPTION:
        _shown_apart(state, step)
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
    _add(state, step, {"kind": "sum_of", "left": left, "right": right, "decision_ids": [slot]})
    _one_span_when_collapsed(state, step)


def _sides_read_whole(state: _Lowering, step: Step, inputs: Mapping[str, str]) -> None:
    """A `side_read_whole` problem for a step over two results that takes a read holding
    every member of a side nobody named as one of them, `inputs` each side's field and
    the requirement it reads as lowered: the read itself, or its years totalled per
    party (`_same_years`). The side cannot say which member it takes, so admission
    refuses it (`planner.shapes.open_on_whole_side`). The fix totals each such read per
    period, once however many sides take it, and points the step at the total."""
    lowered = {r["id"]: r for r in state.requirements}
    whole: dict[str, str] = {}
    for name, lowered_id in inputs.items():
        ref = getattr(step, name)
        if ref is None or state.steps[ref].op is not Op.READ or not state.across.get(ref):
            continue
        read = _input_id(state, ref)
        taken = lowered.get(lowered_id, {})
        if lowered_id == read or (
            taken.get("kind") == "aggregate"
            and taken.get("input_id") == read
            and "entity" in taken.get("group_by", ())
        ):
            whole[name] = ref
    if not whole:
        return
    totals: dict[str, str] = {}
    for ref in dict.fromkeys(whole.values()):
        totals[ref] = _free_id(state, f"{ref}_total", also=totals.values())
    fix = [{"id": total, "op": Op.AGGREGATE.value, "of": ref} for ref, total in totals.items()]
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


def _lower_share_of_total(state: _Lowering, step: Step) -> None:
    """Each member's share of the whole of side `over`: a pooled share over a read
    holding that side open, else a share of the total Search reads for the part's whole."""
    assert step.of is not None and step.over is not None
    part = state.steps[step.of]
    of = _input_id(state, step.of)
    if step.over == _SECTOR and _by_sector(part):
        assert part.of is not None
        # Each sector's share of the total of every sector: the by-sector total's
        # input summed over its sectors, in the periods the part keeps.
        lowered = next(r for r in state.requirements if r["id"] == part.id)
        whole_id = _free_id(state, f"{step.id}_whole")
        _add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": lowered["input_id"],
                "reduction": lowered["reduction"],
                "group_by": [c for c in lowered["group_by"] if c != "breakdown"],
            },
            id_=whole_id,
        )
        _add_pooled_share(state, step, of, whole_id, axis=_SECTOR)
        return
    if step.over == _SECTOR and part.op is Op.READ:
        # Each sector's share of the read's total: its sectors totalled, then their sum.
        sectors_id = _free_id(state, f"{step.id}_sectors")
        whole_id = _free_id(state, f"{step.id}_whole")
        for requirement_id, group_by in (
            (sectors_id, ["period", "breakdown"]),
            (whole_id, ["period"]),
        ):
            _add(
                state,
                step,
                {"kind": "aggregate", "input_id": of, "reduction": "sum", "group_by": group_by},
                id_=requirement_id,
            )
        _add_pooled_share(state, step, sectors_id, whole_id, axis=_SECTOR)
        return
    if _open_upstream(state, part, step.over):
        _add_pooled_share(state, step, of, of, axis=step.over)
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
    _scope_not_taken(state, step)
    whole_id = _free_id(state, f"{step.of}_whole")
    _add(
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
    _add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": of},
            "denominator": {"input_id": whole_id},
        },
    )


def _lower_share_of(state: _Lowering, step: Step) -> None:
    assert step.of is not None and step.per is not None
    if (
        step.how == "share"
        and _by_sector(state.steps[step.of])
        and state.reads_of(step.per) == state.reads_of(step.of)
    ):
        # Each sector's share of a total of the same reads: keyed on sector, every
        # sector over the one total.
        _add_pooled_share(
            state,
            step,
            _input_id(state, step.of),
            _input_id(state, step.per),
            axis=_SECTOR,
        )
        return
    _scope_not_taken(state, step)
    numerator, denominator = _same_years(
        state, step, _input_id(state, step.of), _input_id(state, step.per)
    )
    _sides_read_whole(state, step, {"of": numerator, "per": denominator})
    body: dict[str, Any] = {
        "kind": "quotient_of" if step.how == "ratio" else "share_of",
        "numerator": {"input_id": numerator},
        "denominator": {"input_id": denominator},
    }
    if step.how == "ratio" and (keys := _quotient_keys(state, step)) is not None:
        body["axis"], body["denominator_axis"] = keys
    _add(state, step, body)
    _one_span_when_collapsed(state, step)
