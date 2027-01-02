from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.apis.definition_roles import kept_apart
from common.apis.identity_view import is_version_2

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    Severity,
    StatVarReading,
)
from harness.plan.terms.workflow import SelectedSource


def reads_as_asked(
    evidence: RetrievalEvidence,
    approved: SelectedSource,
    *,
    breakdown: tuple[str, int] | None = None,
) -> bool:
    """Whether the retrieval read the approved dataset, or the sum or `breakdown` of it the plan
    asked for.

    dfo-apis stores a calculation as a dataset with an id of its own, so its definition is read
    instead: the approved dataset is its only input, and its one step adds it up keeping apart the
    roles the approved definition states and the breakdown's codes, and nothing else. An approved
    source with no version 2 definition on record cannot show which roles those are, so no
    calculation is taken for it.
    """
    if evidence.spec_id == approved.spec_id:
        return True
    summed, definition = evidence.summed, approved.identity
    if (
        summed is None
        or summed.spec_id != approved.spec_id
        or definition is None
        or not is_version_2(definition)
    ):
        return False
    if breakdown is None and approved.stat_var_reading is not StatVarReading.SUM:
        return False
    breakdowns = set[tuple[str, int]]() if breakdown is None else {breakdown}
    if roles := kept_apart(definition):
        kept = (set(roles),)
    else:
        kept = ({"place"}, set[str]() if breakdowns else {"period"})
    return summed.breakdowns == breakdowns and summed.by in kept


def asked_breakdown(args: Mapping[str, Any]) -> tuple[str, int] | None:
    stated = args.get("breakdown")
    return None if stated is None else (stated["code_system"], stated["level"])


def drift_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
    *,
    breakdown: tuple[str, int] | None = None,
) -> list[EvidenceIssue]:
    """`SOURCE_DRIFT` when the retrieval is neither the dataset approved nor the sum or breakdown of
    it the plan asked for.

    dfo-apis mints a `/v2` dataset id from the canonical form of its definition, so an equal id
    proves the retrieval read the definition the plan was approved with.
    """
    if not reads_as_asked(evidence, approved, breakdown=breakdown):
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_DRIFT,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=f"the retrieval answers as {evidence.spec_id}, not the approved {approved.spec_id}",
                found={"spec_id": evidence.spec_id},
                required={"spec_id": approved.spec_id},
            )
        ]
    if approved.identity is None:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.IDENTITY_UNVERIFIED,
                severity=Severity.WARNING,
                requirement_id=requirement.id,
                detail=(
                    f"source {evidence.spec_id} was approved without an identity document, "
                    "so whether it has drifted since cannot be checked"
                ),
            )
        ]
    return []


SERIES_CODES = frozenset({EvidenceIssueCode.WINDOW_SHORT, EvidenceIssueCode.COVERAGE_GAPS})
