"""One definition binding three recipients, and plans reading it.

`source` is the definition dev `search` answered for ODA to Afghanistan,
Somalia and Haiti in 2020 by every donor (`SPEC_THREE`): it binds all three on
`destination` and leaves `origin` open. `top_donors_plan` is the plan for the
top six donors to each: one read of that definition per recipient, each naming
its one recipient, and a population rank of donors over each. `filtered=True`
adds a filter keeping each read's recipient before its rank.
`recipient_rank_plan` reads aid to Afghanistan by donor from the same
definition and ranks it among every recipient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AskAnswer,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    RankRequirement,
)
from harness.plan.search.envelope import outcome_from_envelope
from harness.plan.state.plan_slots import AskBreakdown
from harness.plan.terms.records import (
    EntityIn,
    Period,
    RankAmong,
    RankDirection,
    Reduction,
    ValueThreshold,
)
from harness.plan.terms.workflow import SelectedSource

_PART = Path(__file__).parents[2] / "fixtures" / "pipeline" / "search_part_three_recipients.json"

SPEC_THREE = "spec_7c3168c2ab0de66325025c37b3c0e924"
RECIPIENTS = ("Afghanistan", "Somalia", "Haiti")
REFS = {
    "Afghanistan": "country/AFG",
    "Somalia": "country/SOM",  # codespell:ignore
    "Haiti": "country/HTI",
}


def part() -> dict[str, Any]:
    """Search's part for the definition, as dev answered it."""
    return json.loads(_PART.read_text())["envelope"]["parts"][0]


def source() -> SelectedSource:
    """The definition as discovery reads Search's part (`outcome_from_envelope`)."""
    (only,) = outcome_from_envelope(json.loads(_PART.read_text())["envelope"]).sources
    return only


def read_id(recipient: str) -> str:
    return f"aid_{recipient.lower()}"


def rank_id(recipient: str) -> str:
    return f"rank_{recipient.lower()}"


def filter_id(recipient: str) -> str:
    return f"only_{recipient.lower()}"


def top_donors_plan(*, filtered: bool = False) -> Plan:
    """The plan reading `SPEC_THREE` once per recipient of `RECIPIENTS`, each read
    answering its own ask through a rank of donors."""
    requirements: list[EvidenceRequirement] = []
    outputs: list[str] = []
    for recipient in RECIPIENTS:
        requirements.append(
            DatasetRequirement(
                id=read_id(recipient),
                measure="official development assistance net disbursements",
                entities=[Entity(name=recipient, role="recipient")],
                across=("donor",),
                period=Period(start=2020, end=2020),
                source_spec_id=SPEC_THREE,
            )
        )
        ranked_input = read_id(recipient)
        if filtered:
            requirements.append(
                FilterRequirement(
                    id=filter_id(recipient),
                    input_id=read_id(recipient),
                    predicates=(EntityIn(names=(recipient,), role="recipient"),),
                )
            )
            ranked_input = filter_id(recipient)
        requirements.append(
            RankRequirement(
                id=rank_id(recipient),
                input_id=ranked_input,
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="donor",
                reduction=Reduction.SUM,
                limit=6,
            )
        )
        outputs.append(rank_id(recipient))
    return Plan(
        question="Which were the top 6 donors to each of Afghanistan, Somalia and Haiti in 2020?",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=requirements,
        asks=tuple(f"Top 6 donors to {recipient} in 2020" for recipient in RECIPIENTS),
        answered=tuple(
            AskAnswer(ask=number, outputs=(output,)) for number, output in enumerate(outputs)
        ),
        ask_breakdowns=tuple(
            AskBreakdown(ask=number, by=("donor",)) for number in range(len(RECIPIENTS))
        ),
        status=PlanStatus.DRAFT,
    )


def recipient_rank_plan() -> Plan:
    """Aid to Afghanistan by donor read from `SPEC_THREE`, answering as itself through a
    filter keeping positive values, and a `population` rank of recipients over that
    filter."""
    read = DatasetRequirement(
        id="aid",
        measure="official development assistance net disbursements",
        entities=[Entity(name="Afghanistan", role="recipient")],
        across=("donor",),
        period=Period(start=2020, end=2020),
        source_spec_id=SPEC_THREE,
    )
    kept = FilterRequirement(
        id="given", input_id="aid", predicates=(ValueThreshold(op="gt", value=0),)
    )
    rank = RankRequirement(
        id="top_recipients",
        input_id="given",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="recipient",
        reduction=Reduction.SUM,
    )
    return Plan(
        question="Where does Afghanistan rank among recipients, and who gives it aid?",
        answer_mode=AnswerMode.SERIES,
        evidence_requirements=[read, kept, rank],
        asks=("Afghanistan's rank among recipients", "Aid to Afghanistan by donor"),
        answered=(
            AskAnswer(ask=0, outputs=("top_recipients",)),
            AskAnswer(ask=1, outputs=("given",)),
        ),
        status=PlanStatus.DRAFT,
    )
