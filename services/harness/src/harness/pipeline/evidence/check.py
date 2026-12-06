"""Does what was found satisfy what a requirement asks for?

`check_evidence` compares one `DatasetRequirement` with `RetrievalEvidence`,
the facts known about a retrieval. Only a dataset requirement has evidence to
check -- a derived requirement rests on one through the chain the plan's
requirement graph already validates. Before approval that evidence comes from
the source discovery selected (`evidence_from_source`), so a requirement a
source cannot meet is refused before anyone approves the plan. At run time it
comes from the manifest `get_data` returned (`evidence_from_manifest`), which
also carries each series' observation count and first and last periods, so
the same function then checks what was retrieved against what was approved:
the identity is still the one approved, the required entities came back,
each series covers the period with one observation per year, and rows were
returned.

`measure` is not compared here: it is prose, and the structural stand-in for
it is the `spec_id` and the identity document it hashes, which this module
already holds stable through `SOURCE_DRIFT`. What is new is that the identity
describes a measure rather than enumerating one -- a schema-shaped identity
names up to five schema properties and pins no dcid, which is how one
definition legitimately covers hundreds of stat_vars -- so the definition's
own binding under a stable identity is checked separately, by
`STAT_VAR_FAMILY_MOVED`: the digest of the family `search` stated at
approval (`resolved.shape.member_digest`) against the digest of the family
the mint admitted at execution (the manifest trace's `family_member_digest`).
Both digest every member the bindings admit, before the mint reduces the
family to the members no other member dominates. A side that states no
digest leaves membership unverified (`_digest_issues`).
The stat_vars a retrieval's per-series statistics name are a different
thing, coverage rather than binding: a series absent from them may
simply hold no data for the entities and years asked, which is sparsity, not
drift, so `STAT_VAR_MEMBERSHIP_DRIFT` never reads that set. Two residuals are
unchecked: membership can drift between two `get_data` calls against one
`spec_id` inside a single run, which an approval-versus-execution comparison
does not see; and this reads the manifest's resolved binding, not the
stat_var that reached analysis, so which series the mint picked when it
bound several stays unverified.

`evidence_from_manifest` also reads `provenance_ref`/`provenance_label` off
the manifest's own `citation.sources`, so a requirement's stated source is
compared against what was actually retrieved, not only against what
discovery offered before approval.

Every finding is an `EvidenceIssue` with a severity. An `ERROR` means the
requirement is not met -- a missing entity the run cannot leave out
(`_left_out_severity`), a role-ambiguous or wrong-sided entity, a
population of every member that no open axis of the source holds, a currency
or price basis that names something other than what was asked for, a source
pinned or stated that does not match what was found, a definition whose
identity is unknown, is no longer the one approved, or does not bind a
required entity, a retrieval that returned no rows or whose grain is not
annual, or (when `coverage.on_missing` is `"fail"`) a coverage window or a
series short of the period. A `WARNING` means it could not be verified from
this evidence -- accepted, but recorded for the approval summary. What a
sparse envelope leaves out (its data, its entities, its window) and the years
a retrieved series is missing are unverified at the severity the
requirement's `coverage` asks for, at either origin, so a requirement that
fails on gaps is not defeated by a source that states nothing. The manifest,
though, is the record of what was actually retrieved, so a check that cannot
run there is not a passed check: at manifest origin an unrecognisable or
absent unit is an `ERROR` where at discovery it is a `WARNING`, and missing
per-series statistics -- `None` or an empty list alike -- are always an
`ERROR`, whatever `coverage.on_missing` says, since missing mandatory
metadata is not a gap to report but a result that cannot be checked. `INFO`
records a check that passed and is worth showing.
"""

from __future__ import annotations

from harness.pipeline.evidence.entities import (
    RetrievalEvidence,
    _coverage_severity,
    _entity_issues,
    _role_fits,
)
from harness.pipeline.evidence.matching import _source_issues
from harness.pipeline.evidence.period_scope import _period_issues, _scope_issues
from harness.pipeline.evidence.series import _series_issues
from harness.pipeline.evidence.source_checks import _drift_issues
from harness.pipeline.evidence.units import _unit_issues
from harness.plan.model.requirements import DatasetRequirement, Entity

# `Severity`, `EvidenceIssueCode` and `EvidenceIssue` live in `harness.plan.terms.records`
# so a `Workflow` can carry its findings; they are re-exported here so the
# compiler and executor keep importing them from this module.
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity
from harness.plan.terms.workflow import ResolvedGroup, SelectedSource


def check_evidence(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    *,
    approved: SelectedSource | None = None,
) -> list[EvidenceIssue]:
    """Compare `evidence` with `requirement`, reporting every finding.

    Args:
        requirement: What an acceptable result has to be.
        evidence: What is known about the retrieval.
        approved: The source the plan was approved with, when checking a
            retrieval at run time; its identity is what the manifest's has to
            match, and its resolutions are how a manifest's bare refs are
            matched to the requirement's entity names.

    Returns:
        Every issue found, errors and warnings alike, so one pass reports
        everything the planner or the user has to weigh.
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
                severity=_coverage_severity(requirement),
                requirement_id=rid,
                detail=f"source {evidence.spec_id} states no coverage, so whether it holds data cannot be confirmed",
            )
        )
    if at_discovery and evidence.identity is None:
        # Drift detection compares an approved identity against the manifest's;
        # a source whose identity was never known cannot be protected by it.
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.IDENTITY_UNVERIFIED,
                severity=Severity.ERROR,
                requirement_id=rid,
                detail=f"source {evidence.spec_id} carries no identity document, so drift from it can never be detected",
            )
        )
    if approved is not None:
        issues.extend(_drift_issues(requirement, evidence, approved))
    if not at_discovery:
        issues.extend(_series_issues(requirement, evidence, approved))
    issues.extend(_entity_issues(requirement, evidence, approved))
    issues.extend(_period_issues(requirement, evidence))
    issues.extend(_scope_issues(requirement, evidence))
    if at_discovery or evidence.has_data is not False:
        # A retrieval with no rows says nothing about its source's unit.
        issues.extend(_unit_issues(requirement, evidence))
    issues.extend(_source_issues(requirement, evidence, approved))
    return issues


def errors(issues: list[EvidenceIssue]) -> list[EvidenceIssue]:
    """Return the issues that mean the requirement is not met."""
    return [issue for issue in issues if issue.severity is Severity.ERROR]


def sets_on_role(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedGroup, ...]:
    """The named sets of `source` on a role column `entity`'s role allows, the sets
    `resolve_group` may name it by."""
    return tuple(group for group in source.groups if _role_fits(entity.role, group.role))
