"""Stores a draft program beside its plan and loads it back."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Final

from common.canonical import canonical_digest

from harness.agents.planner.draft.lower import without_removed
from harness.agents.planner.draft.lower_ops import Site
from harness.agents.planner.draft.model import (
    READING_FIELDS,
    STEP_DEFAULTS,
    Declined,
    Draft,
    Op,
    Picked,
    Step,
    inputs,
)
from harness.agents.planner.submit.pins import COMBINE_OPTION
from harness.pipeline.prices import PRICES_SLOT_PREFIX
from harness.plan.model.plan import Plan, authored
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.state.slot import Slot

# The stored program.

# A `planner:` key, so a switch that fails puts it back.
PROGRAM_STATE_KEY = "planner:program"
PROGRAM_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(PROGRAM_STATE_KEY)

logger = logging.getLogger(__name__)


def program_key(plan: Plan) -> str:
    """The key a program is stored under for `plan`: a digest of what the program lowers to. An
    approval and a run change none of it, and two plans of one version differ in it.
    """
    written = authored(plan)
    content = {
        "question": written.question,
        "answer_mode": written.answer_mode.value,
        "requirements": [r.model_dump(mode="json") for r in written.evidence_requirements],
        "decisions": [d.model_dump(mode="json") for d in written.decisions],
        "answered": [a.model_dump(mode="json") for a in written.answered],
        "declined": [d.model_dump(mode="json") for d in written.declined],
        "dropped_asks": list(written.dropped_asks),
    }
    return canonical_digest(content)


def store_program(state: dict[str, Any], plan: Plan, draft: Draft) -> None:
    """Keep `draft` against `plan`, as lowering reads it, so an edit of it and its lowering see the
    same steps. It takes the declines of `plan`, since admission changes breakdown declines on a
    plan a card switch revises.
    """
    draft = without_removed(draft)
    held = {decline.ask_ref for decline in plan.declined}
    declined = {decline.ask for decline in draft.declined}
    draft = draft.model_copy(
        update={
            "declined": (
                *(decline for decline in draft.declined if decline.ask in held),
                *(
                    Declined(ask=decline.ask_ref, why=decline.code.value)
                    for decline in plan.declined
                    if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT
                    and decline.ask_ref is not None
                    and decline.ask_ref not in declined
                ),
            )
        }
    )
    PROGRAM_SLOT.write(
        state,
        {
            "plan": program_key(plan),
            "draft": draft.model_dump(mode="json", by_alias=True, exclude_defaults=True),
        },
    )


def load_program(state: Mapping[str, Any], plan: Plan) -> Draft | None:
    """The program kept for `plan`, or `None`. One kept for another plan is an error: a revision
    that did not move its program (`repinned_program`).
    """
    held = PROGRAM_SLOT.read(state)
    if not isinstance(held, Mapping):
        return None
    if held.get("plan") != program_key(plan):
        logger.error(
            "plan %s: the program kept in the state is another plan's; the plan reads as "
            "one with none",
            plan.version,
        )
        return None
    try:
        return Draft.model_validate(held["draft"])
    except (KeyError, TypeError, ValueError) as exc:
        # The type alone: the error's words quote the stored program.
        logger.error(
            "the program stored for plan %s cannot be read: %s", plan.version, type(exc).__name__
        )
        return None


def prices_sites(plan: Plan, draft: Draft) -> dict[str, Site]:
    reads = {step.id for step in draft.steps if step.op is Op.READ and step.spec is not None}
    written = authored(plan)
    sites = {
        decision.slot: Site(
            "prices",
            tuple(
                r.id
                for r in written.evidence_requirements
                if decision.slot in r.decision_ids and r.id in reads
            ),
        )
        for decision in written.decisions
        if decision.slot.startswith(PRICES_SLOT_PREFIX)
    }
    return {slot: site for slot, site in sites.items() if site.steps}


def drop_program(state: dict[str, Any]) -> None:
    PROGRAM_SLOT.write(state, None)


def repinned_program(
    state: dict[str, Any],
    prior: Plan,
    revised: Plan,
    requirements: Sequence[Mapping[str, Any]],
) -> None:
    """Move the program kept for `prior` onto `revised`, a plan a revision in code made of it with
    `requirements`.

    A read Search settled the pin for takes the pin as its `spec`, keeps its years and leaves the
    rest to the reading. A requirement naming no read step drops the program, and the next entry
    reads `revised` as a plan with none.
    """
    stored = load_program(state, prior)
    if stored is None:
        return
    steps = {step.id: step for step in stored.steps}
    pinned: dict[str, Step] = {}
    for requirement in requirements:
        if requirement.get("whole_of"):
            continue
        step = steps.get(str(requirement.get("id")))
        pin = requirement.get("source_spec_id")
        if step is None or step.op is not Op.READ or not pin:
            logger.error(
                "plan %s revised in code: a requirement names no read of its program, "
                "which is dropped",
                revised.version,
            )
            drop_program(state)
            return
        pinned[step.id] = step.model_copy(
            update={"spec": str(pin), **{name: STEP_DEFAULTS[name] for name in READING_FIELDS}}
        )
    draft = stored.model_copy(
        update={"steps": tuple(pinned.get(step.id, step) for step in stored.steps)}
    )
    store_program(state, revised, draft)


def edited(program: Draft, site: Site, chosen: str) -> Draft | None:
    """`program` with `site`'s edit for option `chosen`, `None` where the edit takes no such option
    or its step is gone. Prices leave the program as it is, to be lowered again.
    """
    if site.edit == "prices":
        return program
    (step_id,) = site.steps
    step = next((s for s in program.steps if s.id == step_id), None)
    if step is None:
        return None
    if site.edit == "separate":
        return _without_sum(program, step, chosen)
    try:
        value: Any = int(chosen) if site.edit == "n" else chosen
        picked = (step.picked or Picked()).model_copy(update={site.edit: value})
        Picked.model_validate(picked.model_dump())
    except ValueError:
        return None
    return program.model_copy(
        update={
            "steps": tuple(
                s.model_copy(update={"picked": picked}) if s.id == step_id else s
                for s in program.steps
            )
        }
    )


def _without_sum(program: Draft, step: Step, chosen: str) -> Draft | None:
    """`program` without the sum `step`, its two inputs answering its asks. `None` for the option of
    adding them, where a step reads the sum, or where an input has another year pick than the
    sum.
    """
    if chosen == COMBINE_OPTION or step.op is not Op.COMPARE or step.how != "sum":
        return None
    if any(step.id in inputs(other) for other in program.steps):
        return None
    operands = {step.of, step.with_}
    years = step.picked.years if step.picked is not None else None
    held = {
        s.picked.years for s in program.steps if s.id in operands and s.picked and s.picked.years
    }
    if years is not None and held - {years}:
        return None

    def taking_over(s: Step) -> Step:
        update: dict[str, Any] = {"ask": tuple(sorted({*s.ask, *step.ask}))}
        if years is not None:
            update["picked"] = (s.picked or Picked()).model_copy(update={"years": years})
        return s.model_copy(update=update)

    return program.model_copy(
        update={
            "steps": tuple(
                taking_over(s) if s.id in operands else s for s in program.steps if s.id != step.id
            )
        }
    )


OPTIONAL_ORDER = (
    "measure",
    "who",
    "across",
    "from_",
    "to",
    "last",
    "by",
    "over",
    "n",
    "how",
    "change",
    "per_period",
    "without",
    "unit",
    "code",
    "source",
)
