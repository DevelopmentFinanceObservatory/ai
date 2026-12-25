"""The source checks: drift and series codes."""

from __future__ import annotations

from common.apis.identity_view import is_version_2
from data_mcp.get_data.scope import kept_apart

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    Severity,
    StatVarReading,
)
from harness.plan.terms.workflow import SelectedSource

# --- Run time: what was retrieved against what was approved -------------------


def reads_approved(evidence: RetrievalEvidence, approved: SelectedSource) -> bool:
    """Whether the retrieval read the dataset the plan was approved with, the way the plan
    reads it.

    That is the approved dataset itself, or, for a source the plan reads summed
    (`SelectedSource.stat_var_reading`), the plain sum of it. dfo-apis stores a sum as a
    calculation with an id of its own, so the sum's definition is read instead: the approved
    dataset is its only input, and its one step adds it up keeping apart the roles the
    approved definition states (`data_mcp.get_data.scope.kept_apart`), as `get_data` asks
    for it. A definition that states no role is summed by place, or into one total where its
    measure has none. An approved source with no version 2 definition on record cannot show
    which roles those are, so no sum is taken for it.
    """
    if evidence.spec_id == approved.spec_id:
        return True
    summed, definition = evidence.summed, approved.identity
    if (
        summed is None
        or summed.spec_id != approved.spec_id
        or approved.stat_var_reading is not StatVarReading.SUM
        or definition is None
        or not is_version_2(definition)
    ):
        return False
    roles = kept_apart(definition)
    return summed.by == roles if roles else summed.by in (("place",), ("period",))


def drift_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
) -> list[EvidenceIssue]:
    """`SOURCE_DRIFT` when the retrieval is neither the dataset approved nor the sum of it
    the plan asked for (`reads_approved`).

    A `/v2` dataset id is content-addressed: dfo-apis mints it from the canonical form of
    its definition (`mint_spec_id(canonicalize(definition))`), and the definition states
    the StatVar or family it binds. The version's dataset equal to the approved dataset
    id therefore proves the retrieval read the definition, and the membership, the plan
    was approved with. The id of a calculation is minted the same way, from its inputs and
    steps, so the plain sum of the approved dataset proves as much. Any other dataset, and
    any other calculation, is not the retrieval that was approved.
    An approved source that held no identity is recorded as `IDENTITY_UNVERIFIED`, a
    WARNING.
    """
    if not reads_approved(evidence, approved):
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
