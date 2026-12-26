"""What the planner run carries over from the plan it revises: patched plans, picks, and the problems a draft call reports."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import ConfigDict, ValidationError, create_model

from harness.agents.planner.draft.lower import (
    Lowered,
    lists_for_totals,
    lowered,
    shares_of_one_total,
)
from harness.agents.planner.draft.lower_reads import unpinned_read
from harness.agents.planner.draft.model import (
    PICK_OPS,
    Draft,
    DraftError,
    Op,
    Picked,
    Problem,
    Readings,
    raw_steps,
)
from harness.agents.planner.draft.model import Step as DraftStep
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.agents.planner.prompt.refusals import CAUSE, USER_WHY, problem
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import steps as steps_
from harness.pipeline.prices import PRICES_OPTIONS
from harness.pipeline.translation.discovery.search import search_part as discovery_search_part
from harness.plan.model.decisions import is_code_written
from harness.plan.model.plan import Plan, authored
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.state.plan_slots import (
    AMENDMENT_ENTRY_SLOT,
    DECISION_PICK_SLOT,
    PICKS_WARNED_ONE_TOTAL_SLOT,
    PICKS_WARNED_SLOT,
)
from harness.plan.state.slot import Slot
from harness.plan.texts import ASK_USER_NAME, GET_SKILL_NAME
from harness.tools.shared import get_skill_fields

# The most problems one `plan` answer lists, as admission caps a refusal's fields.
MAX_PROBLEMS = 10
# The outcome of a `plan` answer that lists problems.
PROBLEMS = "problems"


def patched_whole(prior: Plan) -> Plan:
    """`prior` as the plan a whole program's patch amends, so the plan admitted states
    exactly the program's account of the asks. A patch's answers and its declines
    naming an ask replace whatever accounted for that ask before
    (`harness.plan.model.plan.Plan.amend`), and the program accounts for every ask; a decline
    naming no ask stays for the plan's life, and no patch removes it, so `prior` is
    amended without them. The program states none, since every draft decline names
    its ask."""
    return prior.model_copy(
        update={"declined": tuple(d for d in prior.declined if d.ask_ref is not None)}
    )


def replacing(arguments: Mapping[str, Any], prior: Plan) -> dict[str, Any]:
    """`arguments`, a whole program's `propose_plan` arguments, as a patch of `prior`
    that leaves nothing of it: its version, and each requirement and decision of the
    plan as the model wrote it (`harness.plan.model.plan.authored`) the program does
    not state, less the decisions admission writes itself
    (`harness.plan.model.decisions.is_code_written`).
    The patch keeps `prior`'s question, which admission holds fixed for the turn."""
    written = authored(prior)
    ids = {r["id"] for r in arguments.get("evidence_requirements") or ()}
    slots = {d["slot"] for d in arguments.get("decisions") or ()}
    return {
        **{name: value for name, value in arguments.items() if name != "question"},
        "amends_version": prior.version,
        "removed_evidence_requirements": [
            r.id for r in written.evidence_requirements if r.id not in ids
        ],
        # Admission writes the decisions it owns again on every proposal, so the
        # patch leaves them to it.
        "removed_decisions": [
            d.slot for d in written.decisions if d.slot not in slots and not is_code_written(d)
        ],
    }


def card_lines(plan: Plan) -> list[str]:
    """`plan`'s steps as its card words them (`harness.cards.plan_card.display.card_rows`), one
    line each, label then description; an uncompiled plan's requirements in words."""
    if plan.translation is None or plan.workflow is None:
        return [str(row["sentence"]) for row in steps_.requirement_rows(plan)]
    return [f"{row['label']}: {row['description']}" for row in plan_display.card_rows(plan)]


def handed_back(
    change: str | None, answered: tuple[str, str] | None
) -> tuple[str, Literal["amendment", "answer"]] | None:
    """The words a new question hands back: the user's answer on a run that resumed
    on one, else the change; `None` with no change."""
    if change is None:
        return None
    if answered is not None:
        return answered[1], "answer"
    return change, "amendment"


def answered_asks(plan: Plan | None) -> frozenset[str]:
    """The asks `plan` answered, by text."""
    if plan is None:
        return frozenset()
    return frozenset(plan.asks[a.ask] for a in plan.answered if a.ask < len(plan.asks))


def proposal_arguments(proposal: Proposal) -> dict[str, Any]:
    """`proposal` as `propose_plan` arguments, the fields at their default left out."""
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, default in _PROPOSAL_DEFAULTS.items()
        if (value := getattr(proposal, name)) != default
    }


_PROPOSAL_DEFAULTS = {name: getattr(Proposal(), name) for name in Proposal.__dataclass_fields__}


def search_part(step: DraftStep) -> dict[str, Any]:
    """The Search part for an unpinned read, with no time, so Search answers with the
    years its source holds.

    The part is built as translation builds it
    (`harness.pipeline.translation.discovery.search.search_part`) from the
    requirement the read lowers to
    (`harness.agents.planner.draft.lower_reads.unpinned_read`): parties
    with their roles (`party_role`), and only the sides of a flow as open roles
    (`requirement_open_roles`). A unit in constant prices with no base year goes
    without one.

    Raises:
        ValidationError: If the read lowers to no dataset requirement.
    """
    # The part sends no time, so the requirement's years are any year it validates.
    body = unpinned_read(step, (2000, 2000))
    unit = body.pop("unit", None) or body.pop("search_unit", None)
    requirement = DatasetRequirement.model_validate(body)
    part = dict(discovery_search_part(requirement, requirement.measure))
    part.pop("time", None)
    if unit is not None:
        year = unit.get("base_year")
        prices = (
            f"{unit['prices']} {year}" if unit["prices"] == "constant" and year else unit["prices"]
        )
        part["unit"] = f"{prices} {unit['currency']}"
    return part


def fixed_options(labels: Sequence[str]) -> list[dict[str, str]]:
    """The fixed options a refusal offers whose labels `labels` are, else the labels."""
    for fixed in (COMBINATION_OPTIONS, PRICES_OPTIONS):
        if sorted(labels) == sorted(option["label"] for option in fixed):
            return [dict(option) for option in fixed]
    return [{"label": label} for label in labels]


def lower_settling(
    draft: Draft, readings: Readings, *, kind: EntryKind = "repair"
) -> tuple[Lowered | list[dict[str, Any]], list[dict[str, str]], Draft]:
    """`draft` lowered (`harness.agents.planner.draft.lower.lowered`) as a `plan` call lowers it,
    the fix of
    each problem the server settles alone applied first, or the problems left; each
    settled problem's step, field and code; and the draft lowered, with those fixes.
    On an amendment (`kind`), a pick the user's change leaves nothing to apply to
    (`picked_not_used`) is dropped as settled; on any other entry it is a problem.
    A sum listed by a side its asks total across is totalled first (`lists_for_totals`), here
    alone, so a stored program lowers to the plan it was admitted as."""
    settled_all: list[dict[str, str]] = []
    if listed := lists_for_totals(draft, readings):
        draft = _with_fixes(draft, listed)
        settled_all += _settled_entries(listed)
    for _ in range(2):
        try:
            return lowered(draft, readings), settled_all, draft
        except DraftError as exc:
            settled = [p for p in exc.problems if _settled_alone(p, kind=kind)]
            if not settled or len(settled) < len(exc.problems):
                return [from_draft(p) for p in exc.problems], settled_all, draft
            draft = _with_fixes(draft, settled)
            settled_all += _settled_entries(settled)
    return lowered(draft, readings), settled_all, draft


def _with_fixes(draft: Draft, settled: Sequence[Problem]) -> Draft:
    """`draft` with each step a `settled` problem names replaced by its one fix."""
    fixes = {p.step: DraftStep.model_validate(p.fix[0]) for p in settled}
    return draft.model_copy(update={"steps": tuple(fixes.get(s.id, s) for s in draft.steps)})


def _settled_entries(settled: Sequence[Problem]) -> list[dict[str, str]]:
    """Each `settled` problem as the run records what the server set."""
    return [{"step": p.step, "field": p.field, "code": p.code} for p in settled]


def _settled_alone(problem: Problem, *, kind: EntryKind) -> bool:
    """Whether the server writes `problem`'s fix itself: the one legal value is the
    step without the fields it may not state, or, on an amendment, the step without a pick
    the user's change left nothing to apply to."""
    codes = {"field_not_taken"}
    if kind == "amendment":
        codes.add("picked_not_used")
    return (
        problem.code in codes and len(problem.fix) == 1 and problem.fix[0].get("id") == problem.step
    )


# Who opened the planner's entry, which decides how a redraft may treat a pick:
# the user's words, a repair of a refused plan, or the replan of a prices pick.
EntryKind = Literal["amendment", "repair", "pick"]
# The fields of a pick (`harness.agents.planner.draft.model.Picked`).
_PICK_FIELDS = ("n", "years", "scope")


def entry_kind(state: Mapping[str, Any]) -> EntryKind:
    """Who opened the planner's current entry, read off the marks the entry opened
    with: the user's words (`harness.plan.state.plan_slots.AMENDMENT_ENTRY_SLOT`), a pick on the card
    (`DECISION_PICK_STATE_KEY`, which only a prices pick leaves to the planner), or
    neither, a repair."""
    if AMENDMENT_ENTRY_SLOT.read(cast(Any, state)):
        return "amendment"
    if DECISION_PICK_SLOT.read(state) is not None:
        return "pick"
    return "repair"


def lowered_draft(
    draft: Draft,
    state: dict[str, Any],
    *,
    prior_program: Draft | None,
    kind: EntryKind,
    prior_plan: Plan | None = None,
) -> tuple[Lowered | list[dict[str, Any]], list[dict[str, Any]], Draft]:
    """What a `plan` call's `draft` lowers to on `state`, or its problems; the fields
    the server set; and the draft as lowering took it, which a compiled plan stores:
    the user's picks on `prior_program` carried by step id (`carried_picks`, over the
    steps the entry has warned of, by reason, `warned_steps`), then lowering with the
    fixes the server settles alone (`lower_settling`), reading the user's prices
    against `prior_plan`, the plan admission reads the draft against (`on_record`),
    on every reading in the conversation
    (`harness.agents.planner.draft.model.Readings.from_state`), whatever the brief
    lists."""
    warned = frozenset(warned_steps(state, PICKS_WARNED_SLOT))
    readings = Readings.from_state(state, plan=prior_plan)
    # The user's words may make a picked share a share of one total, which drops the pick.
    one_total = shares_of_one_total(draft, readings) if kind == "amendment" else frozenset()
    draft, problems, restored = carried_picks(
        draft,
        prior_program,
        kind=kind,
        warned=warned,
        one_total=one_total,
        warned_one_total=frozenset(warned_steps(state, PICKS_WARNED_ONE_TOTAL_SLOT)),
    )
    server_set = [
        {"step": step_id, "field": "picked", "code": "pick_restored"} for step_id in restored
    ]
    if problems:
        return [from_draft(p) for p in problems], server_set, draft
    found, settled, draft = lower_settling(draft, readings, kind=kind)
    return found, server_set + settled, draft


def warned_steps(
    state: Mapping[str, Any], slot: Slot[Sequence[str] | None, Sequence[str]]
) -> list[str]:
    """The ids of the picked steps a dropped-pick problem (`picked_step_dropped`) has
    named to the model on the entry for the reason `slot` holds: left out
    (`PICKS_WARNED_SLOT`) or made a share of one total
    (`PICKS_WARNED_ONE_TOTAL_SLOT`) (`_Run.warn`)."""
    return [str(step_id) for step_id in slot.read(state) or ()]


def carried_picks(
    draft: Draft,
    prior: Draft | None,
    *,
    kind: EntryKind,
    warned: Collection[str],
    one_total: Collection[str] = (),
    warned_one_total: Collection[str] = (),
) -> tuple[Draft, list[Problem], list[str]]:
    """`draft` with the user's picks on `prior`, the program it redrafts, carried by
    step id (`harness.agents.planner.draft.model.Step.picked`); the problems it draws; and the ids
    of the steps whose pick the server put back. `kind` is who opened the entry.

    A step of `prior` holding a pick keeps it in `draft` where a step of the same id and
    an op that takes the pick (`harness.agents.planner.draft.model.PICK_OPS`) is there; a pick the
    step leaves out is put back, and a count equal to the picked one restates it. Only the
    user's words, on an amendment, change a pick: a count the step states wins over
    the picked one, and so does another picked value. On a repair or a pick's replan
    either is a problem. A pick on a step `prior` gave none is a problem on any entry.

    A picked step `draft` leaves out, or gives an op that cannot take the pick, is a
    problem naming the pick: on a repair or a pick's replan each time, since nothing
    the user said removes it, and on an amendment until the model has read it once
    (`warned` holds the ids it has read named), so a draft that leaves it out again is
    taken as the change removing it. A share an amendment's draft makes a share of
    one total (`one_total`, `harness.agents.planner.draft.lower.shares_of_one_total`), which holds
    no picked share denominator, is named the same way: a problem naming the pick until
    the model has read that problem (`warned_one_total`; a warning for the step left
    out is no warning about one total, nor the reverse), then the change asking for
    one total, which drops the
    pick from what the step holds and what it states. On any other entry the run
    refuses such a draft first (`scope_picks_not_held`).
    """
    held = {
        step.id: (step.picked, step.op)
        for step in (prior.steps if prior is not None else ())
        if step.picked is not None
    }
    words = kind == "amendment"
    problems: list[Problem] = []
    restored: list[str] = []
    steps: list[DraftStep] = []
    kept_ids: set[str] = set()
    for drafted in draft.steps:
        step = drafted
        own = held.get(step.id, (None, None))[0]
        if words and own is not None and own.scope is not None and step.id in one_total:
            kept_ids.add(step.id)
            if step.id not in warned_one_total:
                problems.append(
                    Problem(
                        step.id,
                        "picked",
                        "picked_step_dropped",
                        f"step {step.id} held the user's pick of {_chose(own)}, which the "
                        "user picked on the card and a share of one total cannot hold; keep "
                        "it a share of each member, or send this share again if the "
                        "change asks for one total",
                    )
                )
                steps.append(step)
                continue
            # Named once and sent again: the change asks for the one total.
            own = _without_scope(own)
            step = step.model_copy(update={"picked": _without_scope(step.picked)})
        if own is not None and not _takes(step.op, own):
            own = None
        stated = step.picked or Picked()
        for name in _PICK_FIELDS:
            value = getattr(stated, name)
            if value is None or value == getattr(own, name, None):
                continue
            if own is not None and getattr(own, name) is not None and words:
                continue
            problems.append(_pick_problem(step.id, own, name))
        if own is None:
            steps.append(step)
            continue
        kept_ids.add(step.id)
        echoed = step.n is not None and step.n == own.n
        if step.n is not None and own.n is not None and not echoed and not words:
            problems.append(_pick_problem(step.id, own, "n"))
        carried = Picked(
            **{
                name: getattr(stated, name)
                if words and getattr(stated, name) is not None
                else getattr(own, name)
                for name in _PICK_FIELDS
            }
        )
        if step.n is not None and not echoed:
            carried = carried.model_copy(update={"n": None})
        kept = carried if any(getattr(carried, name) is not None for name in _PICK_FIELDS) else None
        if kept is not None and step.picked != kept:
            restored.append(step.id)
        steps.append(step.model_copy(update={"picked": kept, "n": None if echoed else step.n}))
    for step_id, (own, _) in held.items():
        if step_id in kept_ids or (words and step_id in warned):
            continue
        problems.append(
            Problem(
                step_id,
                "id",
                "picked_step_dropped",
                f"step {step_id} held the user's pick of {_chose(own)}; keep its id and op"
                + (", or leave it out if the change removes it" if words else ""),
            )
        )
    return draft.model_copy(update={"steps": tuple(steps)}), problems, restored


def _without_scope(picked: Picked | None) -> Picked | None:
    """`picked` without its share denominator, `None` where nothing else is left."""
    if picked is None:
        return None
    kept = picked.model_copy(update={"scope": None})
    return kept if kept != Picked() else None


def scope_picks_not_held(draft: Draft, prior: Draft | None, readings: Readings) -> list[str]:
    """The ids of the steps of `prior` holding a picked share denominator that `draft`
    makes a share of one total, which holds no such pick
    (`harness.agents.planner.draft.lower.shares_of_one_total`). Nothing the server writes keeps it,
    and it is the user's, so a run their words did not open ends refused
    (`ProblemCode.USER_PICK_NOT_HELD`)."""
    held = [
        step.id
        for step in (prior.steps if prior is not None else ())
        if step.picked is not None and step.picked.scope is not None
    ]
    if not held:
        return []
    one_total = shares_of_one_total(draft, readings)
    return [step_id for step_id in held if step_id in one_total]


def _takes(op: Op, picked: Picked) -> bool:
    """Whether a step doing `op` takes every field of `picked`."""
    return all(getattr(picked, name) is None or op in PICK_OPS[name] for name in _PICK_FIELDS)


def _chose(picked: Picked) -> str:
    """The user's pick in words, for a problem naming it."""
    if picked.n is not None:
        return str(picked.n)
    if picked.years is not None:
        return f"the {picked.years} of the years"
    return f"{picked.scope} shares"


def _pick_problem(step_id: str, own: Picked | None, name: str) -> Problem:
    """The problem with a step stating a pick other than the one it holds, `own`."""
    if own is None or getattr(own, name) is None:
        say = (
            "picked is the server's record of the user's choices; leave it out of a step "
            "it did not send it on"
        )
    else:
        say = (
            f"the user picked {_chose(own)} on this step; leave picked as the server sent "
            "it and n out"
        )
    return Problem(step_id, "picked" if name != "n" else "n", "picked_not_held", say)


# The answer to an `ask_user` call after another in its response.
SECOND_ASK = problem(
    "",
    "",
    "one_ask_a_turn",
    f"This response calls {ASK_USER_NAME} more than once, and the user answers one "
    "question at a time. Ask this one in your next response, if it still needs asking.",
)

# The tools the planner declares.
DECLARED = frozenset({PLAN_NAME, GET_SKILL_NAME, ASK_USER_NAME})


def unknown_tool(name: str, tools: Sequence[str]) -> dict[str, Any]:
    """The answer to a call of `name`, a tool the planner does not declare."""
    del tools
    return problems_answer([problem("", "", "unknown_tool", f"No tool {name}.")])


def problems_answer(problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The answer listing the first `MAX_PROBLEMS` of `problems`, less what is kept
    for the record and the user (`CAUSE`, `USER_WHY`)."""
    kept = {CAUSE, USER_WHY}
    listed = [{k: v for k, v in each.items() if k not in kept} for each in problems[:MAX_PROBLEMS]]
    return {"outcome": PROBLEMS, "problems": listed}


def from_draft(found: Problem) -> dict[str, Any]:
    """A problem lowering found, as a `plan` call answers it: its text is what to
    change, bounded as such (`REMEDY_CHARS`)."""
    fix = [dict(f) for f in found.fix]
    return problem(found.step, found.field, found.code, "", fix, remedy=found.say)


# `get_skill`'s arguments as data-mcp takes them, so a call it would refuse, such as one
# whose `offset` is no whole number or that names an argument it has none of, is a
# `bad_field` problem, and data-mcp reads the arguments as validated.
GetSkillArguments = create_model(
    "GetSkillArguments",
    __config__=ConfigDict(extra="forbid"),
    **cast(Any, get_skill_fields()),
)


def requirement_problems(exc: ValidationError, step_id: str) -> list[dict[str, Any]]:
    """Why the read `step_id` lowers to no dataset requirement, a `bad_field` problem
    on the field each error names."""
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        names = [str(element) for element in error["loc"] if isinstance(element, str)]
        problems.append(problem(step_id, names[-1] if names else "", "bad_field", error["msg"]))
    return problems


def validation_problems(exc: ValidationError, args: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A `bad_field` problem for each error, on the step it names: by its id, else by
    its place in the list the call sent it in, `reads[i]` or `steps[i]`. A draft holds
    the reads first (`harness.agents.planner.draft.model.raw_steps`), so its index past them is a
    step's."""
    steps = raw_steps(args) or []
    reads = args.get("reads")
    sent = len(reads) if isinstance(reads, list | tuple) else 0
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        loc = error["loc"]
        step = ""
        if len(loc) > 1 and loc[0] == "steps" and isinstance(loc[1], int) and loc[1] < len(steps):
            index, raw = loc[1], steps[loc[1]]
            place = f"reads[{index}]" if index < sent else f"steps[{index - sent}]"
            step = str(raw.get("id") or place) if isinstance(raw, Mapping) else place
        names = [str(element) for element in loc if isinstance(element, str)]
        problems.append(problem(step, names[-1] if names else "", "bad_field", error["msg"]))
    return problems


def mapping(value: object) -> dict[str, Any] | None:
    return {str(key): item for key, item in value.items()} if isinstance(value, Mapping) else None
