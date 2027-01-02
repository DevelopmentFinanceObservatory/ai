"""Plan, source and translation builders shared by the compiler tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import EvidenceRequirement
from harness.plan.search.families import member_digest
from harness.plan.terms.operations import Operation, Translation
from testkit import identity_v2


def _pinned(stat_var: str, fields: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`fields` as a source whose `/v2` definition pins `stat_var`, the one StatVar
    `search` serves for it: two such sources overlap only when they pin one StatVar.
    The definition members `fields` states win over the pin: those of its `identity`
    that differ from the vector `identity_v2.made` edits, so a `made` identity's
    default shape leaves the pin in place."""
    fields = dict(fields or {})
    base = identity_v2.made()
    stated = {
        key: value for key, value in fields.pop("identity", {}).items() if base.get(key) != value
    }
    identity = identity_v2.made(shape={"variable": stat_var}) | stated
    return {
        "served_count": 1,
        "shape_member_digest": member_digest([stat_var]),
        **fields,
        "identity": identity,
    }


def _draft(
    decisions: Sequence[Decision],
    requirements: Sequence[EvidenceRequirement],
    *,
    answer_mode: AnswerMode = AnswerMode.COMPUTED,
) -> Plan:
    return Plan(
        question="How much does Kenya pay to service its debt each year?",
        answer_mode=answer_mode,
        decisions=decisions,
        evidence_requirements=requirements,
        status=PlanStatus.DRAFT,
    )


def _translation(*operations: Operation, terminal: Sequence[str] = ("totals",)) -> Translation:
    return Translation(operations=operations, terminal=terminal)
