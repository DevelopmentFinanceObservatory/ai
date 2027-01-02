from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from common.canonical import canonical_digest
from dfo_analysis_engine.spec.hashed_fields import revision_content

from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.translation.discovery.deadline import canonical
from harness.pipeline.translation.discovery.search import requirement_open_roles
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.families import stat_var_count, stat_var_count_is_floor
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import dataset_of
from harness.plan.state.slot import SessionState
from harness.plan.terms.workflow import SelectedSource


def compact_source(source: SelectedSource, *, selectable: bool = True) -> dict[str, object]:
    """What a model needs to know about a source: enough to judge it, and to name it only when it
    may.

    Refs and identity documents stay out, since the model never writes them. A source that is not
    selectable has no `spec_id` here, so it reaches a referral only through the code that attaches
    candidates from the log.
    """
    open_entity_axes = [
        {"column": axis.column, "members": axis.member_count}
        for axis in source.open_entity_axes or ()
    ]
    varies_by = [axis.property for axis in source.open_axes if not axis.bound]
    return {
        **({"spec_id": source.spec_id} if selectable else {}),
        "sentence": source.sentence,
        "searched_as": source.searched_as,
        "confidence": source.confidence,
        "has_data": source.has_data,
        "measure": source.measure_label,
        "measure_count": _measure_count(source),
        **({"varies_by": varies_by} if varies_by else {}),
        "entities": [{"label": e.label, "role": e.role} for e in source.entities],
        **({"open_entity_axes": open_entity_axes} if open_entity_axes else {}),
        "unit": source.unit_label or source.unit_ref,
        "coverage_window": (
            source.coverage_window.model_dump() if source.coverage_window else None
        ),
        "definition": source.definition,
    }


def _measure_count(source: SelectedSource) -> str | None:
    count = stat_var_count(source)
    if count == 0:
        return None
    return stat_var_count_text(count, floor=stat_var_count_is_floor(source))


def stat_var_count_text(count: int, *, floor: bool) -> str:
    if floor:
        return f"at least {count:,} StatVars"
    return "1 StatVar" if count == 1 else f"{count:,} StatVars"


_RETRIEVAL_KEYS = ("spec_id", "searched_as")


def _retrieval(compact: Mapping[str, object], first: Mapping[str, object]) -> dict[str, object]:
    return {
        **{key: compact[key] for key in _RETRIEVAL_KEYS},
        "coverage_window": compact["coverage_window"],
        **({"has_data": compact["has_data"]} if compact["has_data"] != first["has_data"] else {}),
    }


def described_sources(sources: Sequence[SelectedSource]) -> list[dict[str, object]]:
    """`sources` as a model reads them, each dataset described once, so the result grows with the
    datasets and not with the requirements.

    Two sources are one dataset when their identities are equal apart from the years, or, with no
    identity, when they are described alike and bind the same `shape_member_digest`. Every further
    retrieval adds its `spec_id`, phrase and coverage under `also_retrieved_as`.
    """
    described: list[dict[str, object]] = []
    first_of: dict[bytes, dict[str, object]] = {}
    for source in sources:
        compact = compact_source(source)
        dataset = canonical(
            {"identity": dataset_of(source.identity)}
            if source.identity is not None
            else {
                "described": {
                    key: value
                    for key, value in compact.items()
                    if key not in (*_RETRIEVAL_KEYS, "definition")
                },
                "members": source.shape_member_digest,
            }
        )
        first = first_of.get(dataset)
        if first is None:
            first_of[dataset] = compact
            described.append(compact)
            continue
        if first["definition"] is None:
            first["definition"] = compact["definition"]
        retrieval = _retrieval(compact, first)
        others = cast(list[object], first.setdefault("also_retrieved_as", []))
        if retrieval != _retrieval(first, first) and retrieval not in others:
            others.append(retrieval)
    for entry in described:
        if entry.get("also_retrieved_as") == []:
            del entry["also_retrieved_as"]
    return described


def current_draft(state: SessionState) -> Plan | dict[str, object]:
    plan = load_plan(state)
    if plan is None:
        return problem(
            ProblemCode.PLAN_MISSING,
            "No plan has been proposed yet.",
            outcome=Outcome.STATE_MISSING,
        )
    if plan.status is not PlanStatus.DRAFT:
        return problem(
            ProblemCode.PLAN_NOT_DRAFT,
            f"This plan is {plan.status.value}; only a draft plan is translated.",
            outcome=Outcome.REFUSED,
            detail={"status": plan.status.value},
        )
    return plan


def requirement_revision(requirement: DatasetRequirement) -> str:
    """The content hash of what this requirement searches, plus its pin.

    It must cover every field `search_part` sends, and never `decision_ids`, `coverage` or `id`, so
    an edit elsewhere in the plan leaves it unchanged. The `kept` parties `search_part` adds are not
    covered, since they follow from the pin and the plan's readers.
    """
    content = revision_content(
        requirement, include={"measure", "entities", "period", "unit", "source_spec_id"}
    )
    if open_roles := requirement_open_roles(requirement):
        content["open_roles"] = open_roles
    if requirement.search_unit is not None:
        content["search_unit"] = requirement.search_unit.model_dump(mode="json")
    if requirement.source is not None:
        content["source"] = requirement.source
    if requirement.source_ref is not None:
        content["source_ref"] = requirement.source_ref
    if requirement.source_exclude:
        content["source_exclude"] = True
    if requirement.source_code is not None:
        content["source_code"] = requirement.source_code
    return canonical_digest(content)
