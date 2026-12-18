"""The source checks: drift and series codes."""

from __future__ import annotations

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity
from harness.plan.terms.workflow import SelectedSource

# --- Run time: what was retrieved against what was approved -------------------


def drift_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
) -> list[EvidenceIssue]:
    """`SOURCE_DRIFT` when the retrieval's dataset differs from the one approved.

    A `/v2` dataset id is content-addressed: dfo-apis mints it from the canonical form of
    its definition (`mint_spec_id(canonicalize(definition))`), and the definition states
    the StatVar or family it binds. The version's dataset equal to the approved dataset
    id therefore proves the retrieval read the definition, and the membership, the plan
    was approved with, and any other dataset is not the retrieval that was approved.
    An approved source that held no identity is recorded as `IDENTITY_UNVERIFIED`, a
    WARNING.
    """
    if evidence.spec_id != approved.spec_id:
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


# The findings that name one retrieved series (`EvidenceIssue.entities`).
SERIES_CODES = frozenset({EvidenceIssueCode.WINDOW_SHORT, EvidenceIssueCode.COVERAGE_GAPS})
