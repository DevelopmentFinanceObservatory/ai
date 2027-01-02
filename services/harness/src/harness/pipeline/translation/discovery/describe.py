"""The shapes discovery shows for sources: compact sources, the current draft and the requirement revision."""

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
    """What a model needs to know about a source: enough to judge it, and to name
    it only when it may.

    Refs and identity documents stay out: the model never writes them, and the
    compiler reads them from the log. A source that is not selectable -- a
    candidate among several, a nearest match to an ask with no data -- is
    described without its `spec_id`, so the only way it reaches a referral is
    through the code that attaches candidates from the log. `searched_as` is
    always shown, so a reader sees the phrase that found the source without
    comparing it against the requirement. `measure` is what the source
    measures, by `search`'s label; `measure_count` says how many StatVars
    it holds (`harness.plan.search.families.stat_var_count`), "at least" that many when
    the count is a floor; and `varies_by`, present only when the source has
    axes its definition leaves open, names them; an axis it binds is left out. The description
    names no StatVar.
    `open_entity_axes`, present only when
    the source leaves an entity axis open, names each one and how many members
    it holds, the population a requirement's `across` covers. `definition` carries
    the source's recorded StatVar description (`SelectedSource.definition`).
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
    """How many StatVars `source` holds, in words: "at least" that many when `search` states the count as a floor.

    A served count is exact. Without one, the confirmed members are a floor
    when `search` says so (`stat_var_member_count_exact`).
    """
    count = stat_var_count(source)
    if count == 0:
        return None
    return stat_var_count_text(count, floor=stat_var_count_is_floor(source))


def stat_var_count_text(count: int, *, floor: bool) -> str:
    """`count` StatVars in words, "at least" that many when the count is a `floor`."""
    if floor:
        return f"at least {count:,} StatVars"
    return "1 StatVar" if count == 1 else f"{count:,} StatVars"


# The members of a source's description that name one retrieval of it: the
# spec_id it is retrieved under and the phrase its requirement was searched as.
_RETRIEVAL_KEYS = ("spec_id", "searched_as")


def _retrieval(compact: Mapping[str, object], first: Mapping[str, object]) -> dict[str, object]:
    """One retrieval of the dataset `first` describes: its `_RETRIEVAL_KEYS`, the
    coverage Search states for its period, and `has_data` when it differs from `first`'s."""
    return {
        **{key: compact[key] for key in _RETRIEVAL_KEYS},
        "coverage_window": compact["coverage_window"],
        **({"has_data": compact["has_data"]} if compact["has_data"] != first["has_data"] else {}),
    }


def described_sources(sources: Sequence[SelectedSource]) -> list[dict[str, object]]:
    """`sources` as a model reads them, each dataset described once.

    A workflow holds one source per retrieval, so a dataset several
    requirements retrieve, under one spec_id or under a copy of it over each
    requirement's own period, appears once per requirement there. Here two
    sources are one dataset when their identities are equal apart from the
    years (`harness.plan.state.plan_slots.dataset_of`), whatever sentence and coverage Search
    states for each period. Two sources that carry no identity are one
    dataset when `compact_source` describes them alike apart from
    `_RETRIEVAL_KEYS` and `definition`, and bind the same `shape_member_digest`
    (both `None` when `search` states none). Each dataset is listed once, as
    its first retrieval, in the order given, with the first definition any of
    its retrievals fetched. Every further retrieval adds its own
    `_RETRIEVAL_KEYS` and `coverage_window`, and its `has_data` when that
    differs from the first's, under `also_retrieved_as`, so the result names
    every spec_id and phrase the workflow holds and the coverage of each
    period, and grows with the datasets, not with the requirements.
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
    """Return the draft plan in session state, or the typed problem a tool answers with."""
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
    """Return the content hash identifying this dataset requirement's own searched content.

    Covers exactly what `search_part` sends to `search` -- `measure`,
    `entities`, `period`, `unit` or `search_unit`, the open role `across` asks for
    (`requirement_open_roles`), the `source` the question names and the
    `source_code`, each stated only when there is one -- plus `source_spec_id`,
    the pin `selectable` honours. Never `decision_ids`, `coverage` or `id`, none of
    which affects what is searched or what a pin resolves to. Canonical JSON
    (RFC 8785) under SHA-256, the same discipline `plan_revision` uses for the
    whole plan: stable across an edit to a different requirement or a
    decision, and changed exactly when this requirement's own searched
    content or pin changes. The `kept` parties `search_part` adds for a pin
    set aside are not covered, since they follow from the pin's source, which
    `source_spec_id` fixes, and from the plan's readers (`_kept_columns`).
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
