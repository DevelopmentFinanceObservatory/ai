"""The source checks: drift and series codes."""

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

# --- Run time: what was retrieved against what was approved -------------------


def reads_as_asked(
    evidence: RetrievalEvidence,
    approved: SelectedSource,
    *,
    breakdown: tuple[str, int] | None = None,
) -> bool:
    """Whether the retrieval read what the plan asked of the approved dataset.

    That is the approved dataset itself, or the calculation `get_data` makes of it for the
    arguments of the approved step: the sum of a source read summed
    (`SelectedSource.stat_var_reading`), or `breakdown`, a sum within each code of a code
    system at one level (`asked_breakdown`). dfo-apis stores a calculation as a
    dataset with an id of its own, so its definition is read instead: the approved dataset is
    its only input, and its one step adds it up keeping apart the roles the approved
    definition states (`common.apis.definition_roles.kept_apart`) and the breakdown's codes, and
    nothing else. A definition that states no role is summed by place, or without one where
    its measure has none. An approved source with no version 2 definition on record cannot
    show which roles those are, so no calculation is taken for it.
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
    """The code system and level the arguments of a `get_data` step break its total down by,
    `None` where they state no breakdown."""
    stated = args.get("breakdown")
    return None if stated is None else (stated["code_system"], stated["level"])


def drift_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
    *,
    breakdown: tuple[str, int] | None = None,
) -> list[EvidenceIssue]:
    """`SOURCE_DRIFT` when the retrieval is neither the dataset approved nor the sum or
    breakdown of it the plan asked for (`reads_as_asked`).

    A `/v2` dataset id is content-addressed: dfo-apis mints it from the canonical form of
    its definition (`mint_spec_id(canonicalize(definition))`), and the definition states
    the StatVar or family it binds. The version's dataset equal to the approved dataset
    id therefore proves the retrieval read the definition, and the membership, the plan
    was approved with. The id of a calculation is minted the same way, from its inputs and
    steps, so the sum or breakdown the plan asked of the approved dataset proves as much. Any other dataset, and
    any other calculation, is not the retrieval that was approved.
    An approved source that held no identity is recorded as `IDENTITY_UNVERIFIED`, a
    WARNING.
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


# The findings that name one retrieved series (`EvidenceIssue.entities`).
SERIES_CODES = frozenset({EvidenceIssueCode.WINDOW_SHORT, EvidenceIssueCode.COVERAGE_GAPS})
