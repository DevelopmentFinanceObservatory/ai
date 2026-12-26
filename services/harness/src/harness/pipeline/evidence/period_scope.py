"""Evidence checks on the period and scope a source covers."""

from __future__ import annotations

from collections.abc import Mapping

from common.apis.identity_view import engine_view, identity_window, is_version_2
from pydantic import JsonValue

from harness.pipeline.evidence.entities import RetrievalEvidence, coverage_severity, named_members
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.groups import identity_side
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Period, Severity
from harness.plan.terms.workflow import ResolvedGroup

# --- Period -------------------------------------------------------------------


def period_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    period = _asked_period(requirement, evidence)
    if evidence.series is not None and evidence.series.num_rows:
        # Non-empty per-series statistics: each series is checked against the
        # period on its own, in `series_issues`, since the union of their
        # windows can hide one entity's shortfall behind another's reach. A
        # manifest whose statistics are `None` or `[]` falls through instead
        # -- `series_issues` reports that as `STATISTICS_UNAVAILABLE`, and
        # this still checks whatever coverage window the evidence states.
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
    """The years `evidence` has to cover: `requirement.period`, or, for a dataset of the
    latest year (`period_latest`), a later year it has moved to since."""
    period, window = requirement.period, evidence.window
    if requirement.period_latest and window is not None and window.end > period.end:
        return Period(start=window.end, end=window.end)
    return period


def held_period(requirement: DatasetRequirement, evidence: RetrievalEvidence) -> Period:
    """The years `series_issues` holds each series to: `requirement.period`,
    running on, where its end is open (`period_end_open`), to the newest year
    the retrieval holds (`RetrievalEvidence.window`), so a series the rest
    outlast is recorded however the run's newest year falls. A dataset of the
    latest year is held to the year it has (`_asked_period`)."""
    period = _asked_period(requirement, evidence)
    window = evidence.window
    if not requirement.period_end_open or window is None or window.end <= period.end:
        return period
    return Period(start=period.start, end=window.end)


def asked_for(period: Period, evidence: RetrievalEvidence) -> str:
    """What a `window_short` finding says the retrieval was asked for.

    That is the requirement's `period`, and also the years the retrieval
    requested where its identity's `requested_window` starts before it, as
    for a read of the dataset from its first year on record
    (`harness.plan.model.requirements.open_window`, `HistorySplit.whole_history`). The finding
    is judged against `period`.
    """
    asked = f"the requirement asks for {period.start}-{period.end}"
    requested = identity_window(evidence.identity or {})
    if not isinstance(requested, dict) or requested.get("kind") != "range":
        return asked
    start, end = requested.get("start_year"), requested.get("end_year")
    if not isinstance(start, int) or start >= period.start:
        return asked
    years = f"every year from {start}" if end is None else f"{start}-{end}"
    return f"{asked}, and its retrieval requests {years}"


# --- Scope: what the definition itself binds ---------------------------------


def scope_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    """Compare the identity document's own scope with the requirement.

    The identity is what `spec_id` hashes, so what it binds is what a
    retrieval against that spec can return. Only what it actually states is
    compared: a member it omits, or an axis its `entities` leaves unbound
    (`_identity_entities`), says nothing. An entity the requirement names is
    compared with the refs the identity binds on the entity's own axis, the
    axis its resolved role names (`harness.plan.search.groups.identity_side`), and with
    no other axis's. A named entity on an axis the identity leaves unbound,
    such as a recipient beside a donor the identity binds, is checked against
    the source's entities alone (`_entity_findings`). Once a named entity
    resolves, the refs the identity binds on axes where the requirement names
    no one, such as the recipients beside a donor it names, are bound wider
    than the requirement (`SCOPE_ENTITIES_WIDER`). With no name resolved, as
    at run time when a manifest's entities carry no label, nothing is compared.

    Either identity version is compared, through its engine view. A ref that is
    a named set's own node, as a version 2 definition binds Africa by `africa`,
    is compared as the parties the source resolves on that set's role column,
    the rows Search bound for it (`DACAfrica`, or the set's members), as a
    requirement naming the set is (`named_members`). The window is compared in
    the engine form (`identity_window`), a version 2 `latest` window as the year it
    elects (`_requested_window`).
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
    """The years `evidence`'s identity asks for, in the engine form (`identity_window`).

    A version 2 definition's `latest` window is the year Search elected, the last year
    the source's coverage states (`harness.pipeline.answer_digest.answer_window`), so it
    reads as a range over that one year, and as nothing to compare where the coverage
    states no window (`period_issues` reports that). A version 1 `latest` window stays
    as stated: the latest observation of each series, which no fixed period holds."""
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
    """The refs `requirement` names on each identity axis, read off the axis of each
    member of the source an entity names (`named_members`,
    `harness.plan.search.groups.identity_side`)."""
    named: dict[str, set[str]] = {}
    for entity in requirement.entities:
        for one in named_members(entity, evidence):
            named.setdefault(identity_side(one.role), set()).add(one.ref)
    return named


def _identity_entities(
    entities: JsonValue, evidence: RetrievalEvidence
) -> dict[str, set[str]] | None:
    """The refs an identity's `entities` binds, by the axis each key names
    (`harness.plan.search.groups.identity_side`); `None` when it states none.

    Search keys an identity by axis (`observationAbout`, `origin`,
    `destination`) and the mint by the caller's graph role (`creditor`,
    `financingRecipient`), so each key is read as the axis it names, and a
    key outside that set, such as a declared `reporter` role, as an axis of
    its own. An axis no key binds a ref on is one the definition does not
    bind, and the source states among its entities what Search reads the
    side as. A required entity sitting on such an axis is checked against
    those entities (`_entity_findings`), so the scope check says nothing
    about it. An empty map, or one with no ref under any key, states none
    exactly as an absent member does: data-mcp writes `entities: {}` to clear
    the filter, which is an unfiltered definition wider than the requirement,
    not one binding nothing. dfo-apis refuses a role with an empty list at
    Search and at the mint alike, so a key with no ref binds nothing.

    A ref naming one of the source's sets on the key's axis reads as the parties
    the source resolves for that set (`_set_parties`).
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
    """The refs of the parties `evidence` resolves for the set `ref` names on `axis`, the
    rows Search bound for it. `ref` names a set by its own node, its registry id, or the
    party its dataset publishes as the set's total (`ResolvedGroup.ref`, `group_id`,
    `total`), so a definition binding Africa by `africa` or by `DACAfrica` names one set.
    A set read as its published total is the party on its role column that any of those
    names; a set read as its members is every party on its column, since no row says
    which set's members it is. Empty where `ref` names no such set or the source
    resolves no party for it."""
    groups = [
        group
        for group in evidence.groups
        if ref in _set_names(group) and identity_side(group.role) == axis
    ]
    totals = {group.role: _set_names(group) for group in groups if group.total is not None}
    return {
        one.ref
        for one in evidence.entities
        if (one.role in totals and one.ref in totals[one.role])
        or (one.role not in totals and any(group.role == one.role for group in groups))
    }


def _set_names(group: ResolvedGroup) -> set[str]:
    """The refs that name `group`: its own node, its registry id, and its published total."""
    return {name for name in (group.ref, group.group_id, group.total) if name is not None}


def _unnamed_axes_issue(
    requirement: DatasetRequirement, bound: Mapping[str, set[str]]
) -> EvidenceIssue:
    """The finding on the refs `bound` an identity binds on each axis where the
    requirement names no one. The definition is bound wider than the requirement."""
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
    """The findings on the refs `wanted` the requirement names on one axis, against
    the refs `bound` the identity binds there."""
    # A required entity is known by name; the refs it binds to are the ones
    # it names (`named_members`), a set's members included. One naming none
    # is already reported as missing or ambiguous, and has no ref to compare.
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
        # A region name legitimately expands into its members, so a definition
        # bound wider than the requirement is recorded, not refused.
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
    # A range with no end year holds every year from its start on.
    if not isinstance(start, int) or not (end is None or (isinstance(end, int) and end >= start)):
        return []
    if start <= period.start and (end is None or period.end <= end):
        return []
    disjoint = period.end < start or (end is not None and end < period.start)
    asked = f"{start} on" if end is None else f"{start}-{end}"
    # A range that shares no year with the period can never cover it; one
    # that merely falls short is a gap the requirement's coverage decides.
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
