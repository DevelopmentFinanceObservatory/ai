"""Evidence checks on the period and scope a source covers."""

from __future__ import annotations

from collections.abc import Mapping

from common.apis.identity_view import engine_view, identity_window, is_version_2
from pydantic import JsonValue

from harness.pipeline.evidence.entities import (
    RetrievalEvidence,
    coverage_severity,
    held_as,
    named_members,
)
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.groups import identity_side
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Period, Severity
from harness.plan.terms.workflow import ResolvedGroup


def period_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    period = _asked_period(requirement, evidence)
    if evidence.series is not None and evidence.series.num_rows:
        # `series_issues` checks each series, since the union of their windows can hide one entity's
        # shortfall behind another's reach.
        return []
    if evidence.window is None:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.PERIOD_UNVERIFIED,
                severity=coverage_severity(requirement),
                requirement_id=requirement.id,
                detail="the source reports no coverage window",
                required=period.model_dump(),
            )
        ]
    if not evidence.window.covers(period):
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.WINDOW_SHORT,
                severity=coverage_severity(requirement),
                requirement_id=requirement.id,
                detail=(
                    f"the source covers {evidence.window.start}-{evidence.window.end}, "
                    f"{asked_for(period, evidence)}"
                ),
                found=evidence.window.model_dump(),
                required=period.model_dump(),
            )
        ]
    return []


def _asked_period(requirement: DatasetRequirement, evidence: RetrievalEvidence) -> Period:
    """`requirement.period`, or a later year a dataset of the latest year has moved to since."""
    period, window = requirement.period, evidence.window
    if requirement.period_latest and window is not None and window.end > period.end:
        return Period(start=window.end, end=window.end)
    return period


def held_period(requirement: DatasetRequirement, evidence: RetrievalEvidence) -> Period:
    """The years `series_issues` holds each series to: an open-ended period runs on to the newest
    year the retrieval has, so a series the rest outlast is recorded.
    """
    period = _asked_period(requirement, evidence)
    window = evidence.window
    if not requirement.period_end_open or window is None or window.end <= period.end:
        return period
    return Period(start=period.start, end=window.end)


def asked_for(period: Period, evidence: RetrievalEvidence) -> str:
    asked = f"the requirement asks for {period.start}-{period.end}"
    requested = identity_window(evidence.identity or {})
    if not isinstance(requested, dict) or requested.get("kind") != "range":
        return asked
    start, end = requested.get("start_year"), requested.get("end_year")
    if not isinstance(start, int) or start >= period.start:
        return asked
    years = f"every year from {start}" if end is None else f"{start}-{end}"
    return f"{asked}, and its retrieval requests {years}"


def scope_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    """Compare what the identity document binds with the requirement.

    Only what it states is compared, and an entity only with the refs on its axis. A named entity on
    an axis the identity leaves unbound is checked against the source's entities in
    `_entity_findings`. With no name resolved, as at run time when a manifest's entities have no
    label, no entity is compared.

    Refs bound on an axis where the requirement names no one make the definition wider than the
    requirement (`SCOPE_ENTITIES_WIDER`).
    """
    if not evidence.identity:
        return []
    issues: list[EvidenceIssue] = []
    bound = _identity_entities(engine_view(evidence.identity).get("entities"), evidence)
    if bound is not None:
        named = _named_axes(requirement, evidence)
        for axis in sorted(named.keys() & bound.keys()):
            issues.extend(_scope_entity_issues(requirement, named[axis], bound[axis]))
        unnamed = sorted(bound.keys() - named.keys())
        if named and unnamed:
            issues.append(_unnamed_axes_issue(requirement, {axis: bound[axis] for axis in unnamed}))
    requested = _requested_window(evidence)
    if isinstance(requested, dict):
        period = _asked_period(requirement, evidence)
        issues.extend(_scope_window_issues(requirement, requested, period=period))
    return issues


def _requested_window(evidence: RetrievalEvidence) -> dict[str, JsonValue] | None:
    """The years `evidence`'s identity asks for, in the engine form.

    A version 2 `latest` window is the last year the source's coverage states, and `None` where it
    states none, which `period_issues` reports. A version 1 `latest` window stays as stated: the
    latest observation of each series, which no fixed period holds.
    """
    identity = evidence.identity or {}
    requested = identity_window(identity)
    if not (
        isinstance(requested, dict) and requested.get("kind") == "latest" and is_version_2(identity)
    ):
        return requested
    if evidence.window is None:
        return None
    year = evidence.window.end
    return {"kind": "range", "start_year": year, "end_year": year}


def _named_axes(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> dict[str, set[str]]:
    named: dict[str, set[str]] = {}
    for entity in requirement.entities:
        for one in named_members(entity, evidence):
            named.setdefault(identity_side(one.role), set()).add(one.ref)
    return named


def _identity_entities(
    entities: JsonValue, evidence: RetrievalEvidence
) -> dict[str, set[str]] | None:
    """The refs an identity's `entities` binds, by axis; `None` when it states none.

    Search keys an identity by axis and the mint by graph role (`creditor`, `financingRecipient`),
    so each key is read as the axis it names, and any other key as an axis of that name.

    An empty map, or one with no ref under any key, reads as absent: data-mcp writes `entities: {}`
    to clear the filter, which is an unfiltered definition wider than the requirement, not one
    binding nothing.
    """
    if not isinstance(entities, dict):
        return None
    bound: dict[str, set[str]] = {}
    for key, values in entities.items():
        axis = identity_side(key)
        refs = (
            {value for value in values if isinstance(value, str)}
            if isinstance(values, list)
            else set()
        )
        for ref in refs:
            bound.setdefault(axis, set()).update(_set_parties(ref, axis, evidence) or {ref})
    return bound or None


def _set_parties(ref: str, axis: str, evidence: RetrievalEvidence) -> set[str]:
    """The refs of the parties `evidence` resolves for the set `ref` names on `axis`, empty where
    there are none.

    A set read as its published total is the party any of the set's names names. A set read as its
    members is every party on its column but another set's total, since no row says which set's
    members it is.
    """
    groups = [
        group
        for group in evidence.groups
        if ref in _set_names(group) and identity_side(group.role) == axis
    ]
    return {
        one.ref
        for group in groups
        for one in held_as(group, evidence)
        if group.total is None or one.ref in _set_names(group)
    }


def _set_names(group: ResolvedGroup) -> set[str]:
    return {name for name in (group.ref, group.group_id, group.total) if name is not None}


def _unnamed_axes_issue(
    requirement: DatasetRequirement, bound: Mapping[str, set[str]]
) -> EvidenceIssue:
    refs = sorted({ref for refs in bound.values() for ref in refs})
    return EvidenceIssue(
        code=EvidenceIssueCode.SCOPE_ENTITIES_WIDER,
        severity=Severity.WARNING,
        requirement_id=requirement.id,
        detail=(
            f"the definition also binds {refs!r} on {sorted(bound)!r}, "
            "where the requirement names no one"
        ),
        found=refs,
        required=[],
    )


def _scope_entity_issues(
    requirement: DatasetRequirement, wanted: set[str], bound: set[str]
) -> list[EvidenceIssue]:
    # A required entity naming no ref is already reported as missing or ambiguous.
    if not wanted:
        return []
    issues: list[EvidenceIssue] = []
    if unbound := wanted - bound:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.SCOPE_ENTITIES_UNBOUND,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"the definition binds {sorted(bound)!r}, which leaves out "
                    f"{sorted(unbound)!r} that the requirement names"
                ),
                found=sorted(bound),
                required=sorted(wanted),
            )
        )
    if wider := bound - wanted:
        # A region name expands into its members, so a wider definition is recorded, not refused.
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.SCOPE_ENTITIES_WIDER,
                severity=Severity.WARNING,
                requirement_id=requirement.id,
                detail=(
                    f"the definition also binds {sorted(wider)!r}, "
                    "which the requirement does not name"
                ),
                found=sorted(bound),
                required=sorted(wanted),
            )
        )
    return issues


def _scope_window_issues(
    requirement: DatasetRequirement, requested: dict[str, JsonValue], *, period: Period
) -> list[EvidenceIssue]:
    kind = requested.get("kind")
    if kind == "latest":
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.SCOPE_WINDOW_SHORT,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    "the definition requests only the latest observation, "
                    f"which can never cover {period.start}-{period.end}"
                ),
                found=requested,
                required=period.model_dump(),
            )
        ]
    if kind != "range":
        return []
    start, end = requested.get("start_year"), requested.get("end_year")
    if not isinstance(start, int) or not (end is None or (isinstance(end, int) and end >= start)):
        return []
    if start <= period.start and (end is None or period.end <= end):
        return []
    disjoint = period.end < start or (end is not None and end < period.start)
    asked = f"{start} on" if end is None else f"{start}-{end}"
    # A range that shares no year with the period can never cover it; one that falls short is a gap
    # the requirement's coverage decides.
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.SCOPE_WINDOW_SHORT,
            severity=Severity.ERROR if disjoint else coverage_severity(requirement),
            requirement_id=requirement.id,
            detail=(
                f"the definition requests {asked}, "
                f"the requirement asks for {period.start}-{period.end}"
            ),
            found=requested,
            required=period.model_dump(),
        )
    ]
