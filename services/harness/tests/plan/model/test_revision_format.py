"""What `plan_revision` and `requirement_revision` hash.

`revision_base_plans.json` has plans and revisions as released code wrote them, and
`revision_base_fields.json` every field a plan had then. A field outside it must be annotated
`HASHED_WHEN_SET`, which keeps it out of the hash at its default.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from pathlib import Path
from typing import Any

import pytest
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET, revision_content
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import DecisionScope, ScopeWords
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.terms.operations import ShareOfOperation, Side
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    LeftOut,
    PlaceLevel,
    PlaceType,
    Severity,
)
from harness.plan.terms.workflow import LeftOutNode, OpenAxis
from pydantic import BaseModel

_FIXTURES = Path(__file__).parents[2] / "fixtures"
_RECORDED: dict[str, dict[str, Any]] = json.loads(
    (_FIXTURES / "graph" / "revision_base_plans.json").read_text()
)
_BASE_FIELDS: dict[str, list[str]] = json.loads(
    (_FIXTURES / "plan" / "revision_base_fields.json").read_text()
)


def _is_hashed_when_set(model: type[BaseModel], name: str) -> bool:
    return any(item is HASHED_WHEN_SET for item in model.model_fields[name].metadata)


def _collect(annotation: object, found: dict[str, type[BaseModel]]) -> None:
    if isinstance(annotation, typing.TypeAliasType):
        annotation = annotation.__value__
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        key = annotation.__qualname__
        if key in found:
            assert found[key] is annotation, f"two models share the name {key}"
            return
        found[key] = annotation
        for field in annotation.model_fields.values():
            _collect(field.annotation, found)
        return
    # `_drop_unset` walks models, mappings and sequences only.
    assert not (isinstance(annotation, type) and dataclasses.is_dataclass(annotation)), annotation
    for argument in typing.get_args(annotation):
        _collect(argument, found)


def _hashed_models() -> dict[str, type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    _collect(Plan, found)
    return found


@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_a_plan_serialised_at_the_base_format_keeps_its_revision(name: str) -> None:
    recorded = _RECORDED[name]

    plan = Plan.model_validate(recorded["plan"])

    assert plan_revision(plan) == recorded["revision"]
    assert plan_revision(Plan.model_validate_json(plan.model_dump_json())) == recorded["revision"]


@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_a_requirement_serialised_at_the_base_format_keeps_its_revision(name: str) -> None:
    recorded = _RECORDED[name]
    plan = Plan.model_validate(recorded["plan"])

    revisions = {
        requirement.id: requirement_revision(requirement)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }

    assert revisions == recorded["requirement_revisions"]


def test_the_recorded_plans_hold_every_field_added_since_the_base_format() -> None:
    # A recorded plan with no instance of a model proves nothing about it, so each added field has
    # to sit in one at its default.
    held: set[tuple[str, str]] = set()

    def walk(value: object) -> None:
        if isinstance(value, BaseModel):
            key = type(value).__qualname__
            for name in type(value).model_fields:
                held.add((key, name))
                walk(getattr(value, name))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                walk(item)

    for recorded in _RECORDED.values():
        walk(Plan.model_validate(recorded["plan"]))
    # No recorded plan has a measure family, so its unset identity is walked here.
    with_election = Plan.model_validate(_RECORDED["aggregate"]["plan"]).model_dump(mode="json")
    with_election["workflow"]["sources"][0]["elected_measure"] = {
        "label": "gross disbursements",
        "alternatives": [
            {"spec_id": "spec_" + "b" * 32, "label": "net disbursements", "axis": "what"}
        ],
    }
    walk(Plan.model_validate(with_election))
    # No recorded plan has any of the models below, so each is walked at its defaults.
    walk(PlaceLevel(level=PlaceType.COUNTRY))
    walk(AskBreakdown(ask=0, by=("donor",)))
    part, whole = RequirementSide(input_id="part"), RequirementSide(input_id="whole")
    walk(ComparisonRequirement(id="comparison", minuend=part, subtrahend=whole))
    walk(ShareOfRequirement(id="share", numerator=part, denominator=whole))
    walk(QuotientRequirement(id="quotient", numerator=part, denominator=whole))
    sides = {"numerator": Side(input="part"), "denominator": Side(input="whole")}
    walk(ShareOfOperation(id="share", requirement_id="share", **sides))
    walk(SumOfRequirement(id="sum", left=part, right=whole))
    walk(LeftOut(name="France", role="donor"))
    walk(LeftOutNode(name="France", role="donor"))
    walk(DecisionScope(choice_id="spec_choice:sector", axis="sector", options=()))
    walk(ScopeWords())
    walk(OpenAxis(property="crsPurpose", summable=True))
    walk(
        EvidenceIssue(
            code=EvidenceIssueCode.WINDOW_SHORT,
            severity=Severity.WARNING,
            requirement_id="debt",
            detail="the source starts after the years asked.",
        )
    )
    added = {
        (key, name)
        for key, model in _hashed_models().items()
        if key in _BASE_FIELDS
        for name in model.model_fields
        if _is_hashed_when_set(model, name)
    }

    assert added
    assert added <= held


def test_a_field_added_since_the_base_format_enters_the_revision_once_set() -> None:
    plan = Plan.model_validate(_RECORDED["rank"]["plan"])
    content = plan.model_dump(mode="json")
    ranked = next(r for r in content["evidence_requirements"] if r["kind"] == "rank")
    operation = next(o for o in content["translation"]["operations"] if o["kind"] == "rank")
    ranked["limit"] = operation["limit"] = 3

    limited = Plan.model_validate(content)

    assert plan_revision(limited) != plan_revision(plan)
    (requirement,) = (r for r in limited.evidence_requirements if isinstance(r, RankRequirement))
    assert revision_content(requirement)["limit"] == 3
    assert "limit" not in revision_content(requirement.model_copy(update={"limit": None}))


@pytest.mark.parametrize(("field", "value"), [("named_years", (2025,)), ("projection_asked", True)])
def test_the_users_asked_years_enter_the_revision_once_held(field: str, value: object) -> None:
    recorded = _RECORDED["aggregate"]
    plan = Plan.model_validate(recorded["plan"])

    held = plan.model_copy(update={field: value})

    assert plan_revision(plan) == recorded["revision"]
    assert field not in plan.model_dump()
    assert plan_revision(held) != recorded["revision"]
    assert plan_revision(Plan.model_validate_json(held.model_dump_json())) == plan_revision(held)


def test_a_qualified_strict_place_level_enters_a_plan_revision_only_when_stated() -> None:
    legacy = PlaceLevel(level=PlaceType.COUNTRY)
    qualified = PlaceLevel(level=PlaceType.COUNTRY, role="recipient", strict=True)

    assert revision_content(legacy) == {"kind": "place_level", "level": "Country"}
    assert revision_content(qualified) == {
        "kind": "place_level",
        "level": "Country",
        "role": "recipient",
        "strict": True,
    }


def test_a_rolling_period_enters_the_revision_once_stated() -> None:
    plan = Plan.model_validate(_RECORDED["growth"]["plan"])
    content = plan.model_dump(mode="json")
    latest = {"anchor": "latest", "offset": 0}
    nine_back = {"anchor": "latest", "offset": -9}
    opened = content["evidence_requirements"][0]
    opened["period_end_open"] = True
    # Its first year on record is its stated start, so nothing is read whole.
    content["first_years"] = [{"requirement_id": opened["id"], "year": opened["period"]["start"]}]
    for section in (content["evidence_requirements"], content["translation"]["operations"]):
        recent, growth = section[1], section[2]
        recent["predicates"][0]["rolling"] = nine_back
        growth["rolling"] = {"window_start": nine_back, "window_end": latest}

    rolling = Plan.model_validate(content)

    assert plan_revision(rolling) != plan_revision(plan)
    dataset, recent, growth = (revision_content(r) for r in rolling.evidence_requirements)
    assert dataset["period_end_open"] is True
    assert recent["predicates"][0]["rolling"] == nine_back
    assert growth["rolling"] == {"window_start": nine_back, "window_end": latest}
    for requirement in plan.evidence_requirements:
        unset = json.dumps(revision_content(requirement))
        assert "rolling" not in unset
        assert "period_end_open" not in unset


@pytest.mark.parametrize(("field", "value"), [("members", True), ("dcid", "country/COD")])
def test_an_entity_field_enters_the_revision_once_set(field: str, value: object) -> None:
    plan = Plan.model_validate(_RECORDED["aggregate"]["plan"])
    content = plan.model_dump(mode="json")
    dataset = next(r for r in content["evidence_requirements"] if r["kind"] == "dataset")
    dataset["entities"][0][field] = value

    stated = Plan.model_validate(content)

    assert plan_revision(stated) != plan_revision(plan)
    (asked,) = (r for r in stated.evidence_requirements if isinstance(r, DatasetRequirement))
    (kept,) = (r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    assert requirement_revision(asked) != requirement_revision(kept)
    assert revision_content(asked)["entities"][0][field] == value
    assert f'"{field}"' not in json.dumps(revision_content(kept))
    assert f'"{field}"' not in plan.model_dump_json()


def test_the_members_a_sum_leaves_out_enter_the_revision_once_named() -> None:
    fields = {"kind": "aggregate", "id": "total", "input_id": "aid", "group_by": ["period"]}
    whole = AggregateRequirement.model_validate(
        fields | {"reduction": "sum", "decision_ids": ["measure"]}
    )
    named = [{"name": "United States", "role": "donor"}]

    without = AggregateRequirement.model_validate(
        whole.model_dump(mode="json") | {"without": named}
    )

    picked = [named[0] | {"dcid": "country/USA"}]
    settled = AggregateRequirement.model_validate(
        whole.model_dump(mode="json") | {"without": picked}
    )

    assert revision_content(without)["without"] == named
    assert revision_content(settled)["without"] == picked
    assert "without" not in revision_content(whole)
    assert "without" not in whole.model_dump(mode="json")


def test_a_sets_published_total_enters_the_revision_once_set() -> None:
    plan = Plan.model_validate(_RECORDED["grouped"]["plan"])
    content = plan.model_dump(mode="json")
    group = content["workflow"]["sources"][0]["groups"][0]
    assert "total" not in group
    group["total"] = "DACEastAfrica"

    read_whole = Plan.model_validate(content)

    assert plan_revision(read_whole) != plan_revision(plan)
    assert read_whole.workflow is not None
    assert read_whole.workflow.sources[0].groups[0].total == "DACEastAfrica"


def test_a_sources_elected_measure_enters_the_revision_once_set() -> None:
    recorded = _RECORDED["aggregate"]
    plan = Plan.model_validate(recorded["plan"])
    content = plan.model_dump(mode="json")
    source = content["workflow"]["sources"][0]
    assert "elected_measure" not in source
    assert plan_revision(plan) == recorded["revision"]
    source["elected_measure"] = {
        "label": "gross disbursements",
        "alternatives": [
            {"spec_id": "spec_" + "b" * 32, "label": "net disbursements", "axis": "what"}
        ],
    }

    elected = Plan.model_validate(content)

    assert plan_revision(elected) != recorded["revision"]
    assert elected.workflow is not None
    assert elected.workflow.sources[0].elected_measure is not None

    prior_revision = plan_revision(elected)
    alternative = content["workflow"]["sources"][0]["elected_measure"]["alternatives"][0]
    alternative["identity"] = None
    assert plan_revision(Plan.model_validate(content)) == prior_revision
    alternative["identity"] = {"stat_var": "net"}
    assert plan_revision(Plan.model_validate(content)) != prior_revision


def test_every_hashed_field_is_in_the_base_format_or_declared_hashed_when_set() -> None:
    """An undeclared field moves every saved plan's revision.

    Annotate a field added to a model with `HASHED_WHEN_SET`, and list a new model's fields in
    `revision_base_fields.json`.
    """
    models = _hashed_models()
    undeclared = {
        key: sorted(name for name in model.model_fields if not _is_hashed_when_set(model, name))
        for key, model in models.items()
    }

    assert undeclared == {key: sorted(names) for key, names in _BASE_FIELDS.items()}


def test_every_hashed_when_set_field_has_a_default() -> None:
    required = [
        f"{key}.{name}"
        for key, model in _hashed_models().items()
        for name, field in model.model_fields.items()
        if _is_hashed_when_set(model, name) and field.is_required()
    ]

    assert required == []
