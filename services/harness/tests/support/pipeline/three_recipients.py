"""One definition binding three recipients and leaving its 85 providers open, and plans reading it:
ODA to Afghanistan, Somalia and Haiti in 2020, as dev Search answered it.
"""

from __future__ import annotations

from typing import Any

from harness.plan.checks.references import AnswerMode
from harness.plan.model.asks import AskBreakdown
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
from harness.plan.search.answer import source_of_answer
from harness.plan.terms.records import (
    EntityIn,
    Period,
    RankAmong,
    RankDirection,
    Reduction,
    ValueThreshold,
)
from harness.plan.terms.workflow import SelectedSource
from testkit import identity_v2

SPEC_THREE = "spec_ab387d3c06be9cea0806acd0aeb05425"
RECIPIENTS = ("Afghanistan", "Somalia", "Haiti")
REFS = {
    "Afghanistan": "country/AFG",
    "Somalia": "country/SOM",  # codespell:ignore
    "Haiti": "country/HTI",
}

DEFINITION: dict[str, Any] = identity_v2.made(
    facets={"provenance": "provenance/ONEDAC2aBilateral"},
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    open_roles=["provider"],
    party_totals="kept",
    roles={"recipient": sorted(REFS.values())},
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac2aAidType": "DAC2aAidType206",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Net",
        },
        "stat_type": "measuredValue",
    },
    window={"from": 2020, "kind": "range", "to": 2020},
)


def part() -> dict[str, Any]:
    recipients = [
        {"about": "where:", "kind": "recipient", "label": name, "node": ref, "origin": "asked"}
        for name, ref in REFS.items()
    ]
    return {
        "index": 0,
        "status": "definite",
        "dataset": {"id": SPEC_THREE, "href": f"/v2/datasets/{SPEC_THREE}"},
        "sentence": (
            "Net disbursements (bilateral flows) to Afghanistan, Haiti, and Somalia from 85 "
            "providers for official development assistance in 2020. Current US dollars · "
            "OECD DAC2a."
        ),
        "coverage": {"kind": "exact", "from": 2020, "to": 2020, "rows": 223},
        "members": {"count": 1, "exact": True, "served": 1},
        "names": [
            *recipients,
            {
                "about": "unit:",
                "kind": "unit",
                "label": "US Dollar",
                "node": "CurrencyUSD",
                "origin": "served",
            },
            {
                "about": "source:",
                "kind": "source",
                "label": "OECD DAC2a (bilateral flows)",
                "node": "provenance/ONEDAC2aBilateral",
                "origin": "served",
            },
        ],
        "entity_axes": [{"role": "provider", "members": 85}],
        "alternatives": [],
        "warnings": [{"code": "sums_components", "severity": "info"}],
    }


def source() -> SelectedSource:
    answered = part()
    return source_of_answer(answered, definition=DEFINITION)


def read_id(recipient: str) -> str:
    return f"aid_{recipient.lower()}"


def rank_id(recipient: str) -> str:
    return f"rank_{recipient.lower()}"


def filter_id(recipient: str) -> str:
    return f"only_{recipient.lower()}"


def top_donors_plan(*, filtered: bool = False) -> Plan:
    """The top donors to each recipient: one read of `SPEC_THREE` per recipient and a population
    rank over each. `filtered` adds a filter keeping each read's recipient before its rank.
    """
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
