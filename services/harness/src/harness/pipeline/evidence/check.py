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
it is the dataset id, which this module holds stable through `SOURCE_DRIFT`. A
`/v2` dataset id is minted from the canonical form of its definition, which states
the StatVar or family it binds, so the version's dataset equal to the approved one
proves the binding too, as does the sum or breakdown of the approved one that the plan
asked for (`drift_issues`).
The stat_vars a retrieval's per-series statistics name are coverage rather
than binding: a series absent from them may simply hold no data for the
entities and years asked, which is sparsity, not drift.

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

from collections.abc import Mapping

from harness.pipeline.evidence.entities import (
    RetrievalEvidence,
    coverage_severity,
    entity_issues,
    role_fits,
)
from harness.pipeline.evidence.matching import source_issues
from harness.pipeline.evidence.period_scope import period_issues, scope_issues
from harness.pipeline.evidence.series import evidence_from_source, series_issues
from harness.pipeline.evidence.source_checks import drift_issues
from harness.pipeline.evidence.units import unit_issues
from harness.plan.model.plan import Plan, read_by_shares
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    SearchUnit,
)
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
                severity=coverage_severity(requirement),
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
        issues.extend(drift_issues(requirement, evidence, approved))
    if not at_discovery:
        issues.extend(series_issues(requirement, evidence, approved))
    issues.extend(entity_issues(requirement, evidence, approved))
    issues.extend(period_issues(requirement, evidence))
    issues.extend(scope_issues(requirement, evidence))
    if at_discovery or evidence.has_data is not False:
        # A retrieval with no rows says nothing about its source's unit.
        issues.extend(unit_issues(requirement, evidence))
    issues.extend(source_issues(requirement, evidence, approved))
    return issues


def errors(issues: list[EvidenceIssue]) -> list[EvidenceIssue]:
    """Return the issues that mean the requirement is not met."""
    return [issue for issue in issues if issue.severity is Severity.ERROR]


def requirements_as_read(
    plan: Plan, sources: Mapping[str, SelectedSource]
) -> dict[str, EvidenceRequirement]:
    """`plan`'s requirements by id, as their data is checked against `sources`, the source each
    dataset requirement is read from, by its id.

    A share is worked out in current prices whatever its amounts were asked in, so a
    requirement only shares read (`read_by_shares`) is held to the currency of its unit alone
    where its source is in other prices. One whose source meets its unit keeps it, so a plan
    approved with its amounts in the prices it states submits the work it was approved with.
    """
    shares = read_by_shares(plan)

    def as_read(requirement: EvidenceRequirement) -> EvidenceRequirement:
        source = sources.get(requirement.id)
        if (
            requirement.id not in shares
            or not isinstance(requirement, DatasetRequirement)
            or requirement.unit is None
            or source is None
            or not errors(unit_issues(requirement, evidence_from_source(source)))
        ):
            return requirement
        searched = SearchUnit.model_validate(requirement.unit.model_dump())
        return requirement.model_copy(update={"unit": None, "search_unit": searched})

    return {requirement.id: as_read(requirement) for requirement in plan.evidence_requirements}


def sets_on_role(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedGroup, ...]:
    """The named sets of `source` on a role column `entity`'s role allows, the sets
    `resolve_group` may name it by."""
    return tuple(group for group in source.groups if role_fits(entity.role, group.role))
