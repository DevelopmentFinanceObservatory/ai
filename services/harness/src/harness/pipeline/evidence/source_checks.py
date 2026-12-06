"""The source checks: drift and series codes."""

from __future__ import annotations

from common.apis.dcid import bare_dcid
from pydantic import JsonValue

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.families import pinned_stat_var

# `Severity`, `EvidenceIssueCode` and `EvidenceIssue` live in `harness.plan.terms.records`
# so a `Workflow` can carry its findings; they are re-exported here so the
# compiler and executor keep importing them from this module.
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity
from harness.plan.terms.workflow import SelectedSource

# --- Run time: what was retrieved against what was approved -------------------


def _drift_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
) -> list[EvidenceIssue]:
    """`SOURCE_DRIFT` when the manifest's spec_id or identity differs from what was approved.

    Either alone is enough: a manifest can carry the approved identity under
    a different spec_id -- or vice versa -- and both mean this is not the
    retrieval the plan was approved to run. Identities are compared only
    when both sides hold one. An approved source that held no identity has
    nothing to drift from, so that check is unverified rather than passed; a
    manifest that carries none is left to the identity check at discovery,
    which already refused the source before approval.

    When the description held stable -- same spec_id, same identity -- this
    also checks `STAT_VAR_MEMBERSHIP_DRIFT`: whether the definition's binding
    under that description held stable too. A description that drifted
    already means "not the retrieval that was approved" on its own, so a
    membership finding on top of it would say nothing new; membership only
    runs once `SOURCE_DRIFT` has not fired. Membership is checked whether or
    not an identity was approved: the binding comparison itself needs no identity, only the
    pinned arm does, and that arm already falls back to the binding
    comparison when a shape is absent or unrecognised. Skipping the check on
    an unknown identity would leave the case with the least protection
    getting the least checking -- exactly where a swapped series would
    otherwise pass unnoticed.
    """
    spec_id_drifted = evidence.spec_id != approved.spec_id
    identity_drifted = (
        approved.identity is not None
        and evidence.identity is not None
        and evidence.identity != approved.identity
    )
    if spec_id_drifted or identity_drifted:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_DRIFT,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"the retrieval answers as {evidence.spec_id}, not the approved {approved.spec_id}"
                    if spec_id_drifted
                    else f"source {evidence.spec_id} no longer has the identity the plan was approved with"
                ),
                found={"spec_id": evidence.spec_id, "identity": evidence.identity},
                required={"spec_id": approved.spec_id, "identity": approved.identity},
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
                found=evidence.identity,
            ),
            *_membership_issues(requirement, evidence, approved),
        ]
    return _membership_issues(requirement, evidence, approved)


def _pinned_stat_var(approved: SelectedSource) -> set[str] | None:
    """The single dcid `approved.identity`'s `shape` pins (`compiler.sources.pinned_stat_var`), bare.

    A pinned identity names its one dcid directly, with no envelope to
    consult and nothing that could be missing from it, so the binding it
    supplies is always known and always complete. An identity of any other
    shape, and one with no `shape` at all, falls through to the digest.
    """
    dcid = pinned_stat_var(approved.identity)
    return {bare_dcid(dcid)} if dcid is not None else None


def _membership_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence, approved: SelectedSource
) -> list[EvidenceIssue]:
    """`STAT_VAR_MEMBERSHIP_DRIFT`, or `STAT_VAR_FAMILY_MOVED` for the family's digest, when the
    definition's binding has moved under a stable identity.

    `SOURCE_DRIFT` holds the definition's *description* stable; this holds
    its *binding* under that description stable. What the retrieval is held
    to depends on what the approval knows of its own binding:

    - A pinned identity (`_pinned_stat_var`) names its one dcid, so the
      retrieved binding, `evidence.resolved_stat_vars` off the manifest's
      `trace`, has to be exactly that dcid; anything else is an ERROR.
    - Otherwise the family's digest decides (`_digest_issues`), and a source
      approved as one series (`served_count` of one) has to be served as one
      StatVar (`_single_series_issues`).

    `evidence.stat_vars`, the coverage set, is never compared: it is silent
    about a StatVar the definition binds that carries no observations for
    the entities and years asked.
    """
    pinned = _pinned_stat_var(approved)
    if pinned is not None:
        return _binding_comparison_issues(requirement, evidence, pinned)
    return [
        *_digest_issues(requirement, evidence, approved),
        *_single_series_issues(requirement, evidence, approved),
    ]


def _digest_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence, approved: SelectedSource
) -> list[EvidenceIssue]:
    """The approved family's digest against the one the mint's trace states.

    Both are computed the same way over the same population, every member the
    bindings admit (`compiler.sources.member_digest`), so a different digest
    is drift, the ERROR `STAT_VAR_FAMILY_MOVED`, and an equal one confirms the
    family. A side that states none (`search` states none for a walk it could
    not finish, and the mint none for a family it could not state whole)
    leaves membership unverified, a WARNING.
    """
    required: JsonValue = {
        "member_count": approved.shape_member_count,
        "member_digest": approved.shape_member_digest,
    }
    found: JsonValue = {
        "member_count": evidence.family_member_count,
        "member_digest": evidence.family_member_digest,
    }
    if approved.shape_member_digest is None or evidence.family_member_digest is None:
        return [_membership_unverified(requirement, found=found, required=required)]
    if evidence.family_member_digest == approved.shape_member_digest:
        return []
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.STAT_VAR_FAMILY_MOVED,
            severity=Severity.ERROR,
            requirement_id=requirement.id,
            detail=(
                f"the definition was approved bound to {approved.shape_member_count} "
                f"StatVars with member digest {approved.shape_member_digest}; the "
                f"retrieval's family holds {evidence.family_member_count} StatVars with "
                f"member digest {evidence.family_member_digest}"
            ),
            found=found,
            required=required,
        )
    ]


def _single_series_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence, approved: SelectedSource
) -> list[EvidenceIssue]:
    """An ERROR when a source approved as one series is served as another number of StatVars.

    `search` states `served_count` once the membership settled, and one
    makes the plan read the source as a single series. A manifest whose
    trace lists no served StatVars proves nothing.
    """
    served = evidence.resolved_stat_vars
    if approved.served_count != 1 or served is None or len(served) == 1:
        return []
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT,
            severity=Severity.ERROR,
            requirement_id=requirement.id,
            detail=(
                f"the definition was approved as one StatVar; the retrieval serves {len(served)}"
            ),
            found=len(served),
            required=1,
        )
    ]


def _binding_comparison_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence, approved_set: set[str]
) -> list[EvidenceIssue]:
    """The retrieved binding against the one dcid a pinned identity names: any difference is an ERROR.

    A manifest whose trace states no binding leaves membership unverified.
    """
    retrieved = evidence.resolved_stat_vars
    if retrieved is None:
        return [_membership_unverified(requirement, found=None, required=[*sorted(approved_set)])]
    retrieved_set = {bare_dcid(v) for v in retrieved}
    if approved_set == retrieved_set:
        return []
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT,
            severity=Severity.ERROR,
            requirement_id=requirement.id,
            detail=(
                f"the definition was approved bound to {sorted(approved_set)!r}, "
                f"the retrieval binds it to {sorted(retrieved_set)!r}"
            ),
            found=sorted(retrieved_set),
            required=sorted(approved_set),
        )
    ]


def _membership_unverified(
    requirement: DatasetRequirement, *, found: JsonValue, required: JsonValue
) -> EvidenceIssue:
    """The WARNING `STAT_VAR_MEMBERSHIP_DRIFT` for a binding not known on both sides."""
    return EvidenceIssue(
        code=EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT,
        severity=Severity.WARNING,
        requirement_id=requirement.id,
        detail="the definition's binding is not known on both sides, so membership cannot be confirmed",
        found=found,
        required=required,
    )


# The findings that name one retrieved series (`EvidenceIssue.entities`).
_SERIES_CODES = frozenset({EvidenceIssueCode.WINDOW_SHORT, EvidenceIssueCode.COVERAGE_GAPS})
