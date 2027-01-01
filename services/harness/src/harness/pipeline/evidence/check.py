"""Whether what was found satisfies what a dataset requirement asks for, checked on the source
discovery selected before approval and on the manifest `get_data` returned at run time.

The manifest is the record of what was retrieved, so a check that cannot run there is no pass: an
absent unit is an `ERROR` where at discovery it is a `WARNING`, and missing per-series statistics
are always an `ERROR`.

`measure` is prose, so the dataset id stands for it (`SOURCE_DRIFT`). A series the statistics leave
out may have no data for what was asked, which is not drift.
"""

from __future__ import annotations

from harness.pipeline.evidence.entities import (
    RetrievalEvidence,
    coverage_severity,
    entity_issues,
    role_fits,
)
from harness.pipeline.evidence.matching import source_issues
from harness.pipeline.evidence.period_scope import period_issues, scope_issues
from harness.pipeline.evidence.series import series_issues
from harness.pipeline.evidence.source_checks import drift_issues
from harness.pipeline.evidence.units import unit_issues
from harness.plan.model.requirements import DatasetRequirement, Entity
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity
from harness.plan.terms.workflow import ResolvedGroup, SelectedSource


def check_evidence(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    *,
    approved: SelectedSource | None = None,
    breakdown: tuple[str, int] | None = None,
) -> list[EvidenceIssue]:
    """`approved` and `breakdown` are given at run time: the source the plan was approved with,
    whose resolutions match a manifest's bare refs to entity names, and the breakdown the
    approved step asked for.
    """
    issues: list[EvidenceIssue] = []
    rid = requirement.id
    at_discovery = evidence.origin == "discovery"
    if evidence.has_data is False:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.NO_DATA_AT_SOURCE
                if at_discovery
                else EvidenceIssueCode.ROWS_EMPTY,
                severity=Severity.ERROR,
                requirement_id=rid,
                detail=f"source {evidence.spec_id} "
                + ("reports no data" if at_discovery else "returned no rows"),
            )
        )
    elif evidence.has_data is None:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.DATA_UNVERIFIED,
                severity=coverage_severity(requirement),
                requirement_id=rid,
                detail=f"source {evidence.spec_id} states no coverage, so whether it holds data cannot be confirmed",
            )
        )
    if at_discovery and evidence.identity is None:
        # A source whose identity was never known cannot be protected by drift detection.
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.IDENTITY_UNVERIFIED,
                severity=Severity.ERROR,
                requirement_id=rid,
                detail=f"source {evidence.spec_id} carries no identity document, so drift from it can never be detected",
            )
        )
    if approved is not None:
        issues.extend(drift_issues(requirement, evidence, approved, breakdown=breakdown))
    if not at_discovery:
        issues.extend(series_issues(requirement, evidence, approved))
    issues.extend(entity_issues(requirement, evidence, approved))
    issues.extend(period_issues(requirement, evidence))
    issues.extend(scope_issues(requirement, evidence))
    if at_discovery or evidence.has_data is not False:
        # A retrieval with no rows says nothing about its source's unit.
        issues.extend(unit_issues(requirement, evidence))
    issues.extend(source_issues(requirement, evidence, approved, breakdown=breakdown))
    return issues


def errors(issues: list[EvidenceIssue]) -> list[EvidenceIssue]:
    return [issue for issue in issues if issue.severity is Severity.ERROR]


def sets_on_role(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedGroup, ...]:
    return tuple(group for group in source.groups if role_fits(entity.role, group.role))
