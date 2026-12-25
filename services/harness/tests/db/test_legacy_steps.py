"""Stored plans, submissions and run records rewritten from the legacy step shape.

`fixtures/plan/legacy_compiled_plans.json` holds 108 plans the planner-entry eval's
recordings compile to, each with its workflow as the compiler wrote it while a
step named its tool as `{server, name}`, and the revision that code computed.
`harness.db.legacy_steps` rewrites each step to name its op by its bare name, and
recomputes from legacy rows the revision, run key and submission digest they
were stored under.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import json
import math
import pickle
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import Enum
from functools import cache
from pathlib import Path
from types import UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
)

import pytest
import rfc8785
from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET, revision_content
from harness.agents.host.surface import child_executor
from harness.db import legacy_steps
from harness.db.legacy_steps import (
    UnreadableCode,
    UnreadablePlanError,
    legacy_digest,
    legacy_key,
    legacy_revision,
    migrate_plan,
    migrate_run_record,
    migrate_step,
)
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.execution.entry import ApprovedWork, approved_work, run_candidate
from harness.pipeline.execution.ledger import (
    RequestAuthorisation,
    RunRecord,
    SourcePolicy,
    idempotency_key,
    submission_content,
)
from harness.pipeline.execution.outcomes import RunOutcome, outcome_from_json
from harness.pipeline.execution.records import Submission
from harness.pipeline.surface.context import ledger_conversation_id
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSchema, schema_matches_pin
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

_CORPUS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "plan" / "legacy_compiled_plans.json").read_text()
)
_IDS = [entry["id"] for entry in _CORPUS]
_PINS = ("implementation_version", "input_schema_hash", "output_schema_hash")
_SECRET = "Which donors gave most to Ethiopia in secret 2019"
_LONE_SURROGATE = "\ud800"


@cache
def _live_schemas() -> dict[str, ToolSchema]:
    surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
    return {schema.name: schema for schema in asyncio.run(surface.list_tools())}


def _pins_match(step: Mapping[str, Any], schema: ToolSchema | None) -> bool:
    return (
        schema is not None
        and schema_matches_pin(schema.parameters, step["input_schema_hash"])
        and schema_matches_pin(schema.output_schema, step["output_schema_hash"])
        and step["implementation_version"] == schema.version
    )


def _unpinned(step: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in step.items() if key not in _PINS}


def _without_tool(step: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in step.items() if key != "tool"}


def _entry(entry_id: str) -> dict[str, Any]:
    return copy.deepcopy(next(entry for entry in _CORPUS if entry["id"] == entry_id))


def _first_entry_naming(tool: str) -> dict[str, Any]:
    return copy.deepcopy(
        next(
            entry
            for entry in _CORPUS
            if any(step["tool"]["name"] == tool for step in entry["plan"]["workflow"]["steps"])
        )
    )


def _requirement_of(kind: str) -> tuple[dict[str, Any], int] | None:
    for entry in _CORPUS:
        for index, requirement in enumerate(entry["plan"]["evidence_requirements"]):
            if requirement.get("kind") == kind:
                return copy.deepcopy(entry), index
    return None


# --- the compiler's output in the op shape --------------------------------------


def _compiled(entry: dict[str, Any]) -> CompileResult:
    """What today's compiler makes of `entry`'s plan over the sources it stored."""
    plan = Plan.model_validate(entry["plan"])
    stored = plan.workflow
    assert stored is not None and plan.translation is not None
    discovered = {}
    for binding in stored.evidence_bindings:
        source = stored.source_of(binding.step_id)
        assert source is not None
        discovered[binding.requirement_id] = source
    return compile_plan(
        plan=plan.model_copy(update={"workflow": None}),
        translation=plan.translation,
        schemas=_live_schemas(),
        discovered=discovered,
    )


def _sums_undecided_version_1_families(entry: dict[str, Any]) -> bool:
    """Whether today's compiler refuses `entry`'s plan only for a sum whose sides read
    version 1 identities. The family check reads `/v2` definitions, so it cannot tell
    two version 1 families apart; a stored plan holding them compiles again only after
    the conversion moves its identities to `/v2` definitions."""
    issues = _compiled(entry).issues
    return bool(issues) and all(
        issue.code is CompileIssueCode.SUM_OVERLAP_UNDECIDED for issue in issues
    )


def _compiled_in_the_op_shape(entry: dict[str, Any]) -> dict[str, Any]:
    """The workflow today's compiler writes for `entry`'s plan, its steps' `tool`
    read as `op`."""
    result = _compiled(entry)
    assert result.workflow is not None, result.issues
    compiled = result.workflow.model_dump(mode="json")
    return {
        **compiled,
        "steps": [
            {
                ("op" if key == "tool" else key): (value["name"] if key == "tool" else value)
                for key, value in step.items()
            }
            for step in compiled["steps"]
        ],
    }


def _with_live_arguments(
    workflow: dict[str, Any], pinned: list[bool], schemas: Mapping[str, ToolSchema]
) -> dict[str, Any]:
    """`workflow` with the pins of each step not marked in `pinned` left out, and
    the arguments of such a step its op's live schema no longer takes."""
    steps = []
    for step, keep in zip(workflow["steps"], pinned, strict=True):
        if keep:
            steps.append(step)
            continue
        schema = schemas.get(step["op"])
        taken = cast(
            "Mapping[str, Any]", (schema.parameters if schema else {}).get("properties", {})
        )
        args = {name: value for name, value in step["args"].items() if name in taken}
        steps.append({**_unpinned(step), "args": args})
    return {**workflow, "steps": steps}


def test_a_captured_plan_compiles_to_its_migrated_workflow() -> None:
    # A step's pins and arguments are compared where its pins still match the live
    # schema; a step whose pins no longer match keeps the pins it was stored with,
    # and is compared on the arguments its op still takes: `get_data` took
    # `without_party_totals` while the compiler wrote it.
    schemas = _live_schemas()
    failed = []
    version_1_sums = []
    for entry in _CORPUS:
        if _sums_undecided_version_1_families(entry):
            version_1_sums.append(entry)
            continue
        stored_steps = entry["plan"]["workflow"]["steps"]
        migrated = cast("dict[str, Any]", migrate_plan(entry["plan"])["workflow"])
        compiled = _compiled_in_the_op_shape(entry)
        pinned = [_pins_match(step, schemas.get(step["tool"]["name"])) for step in stored_steps]
        kept = all(
            {pin: step.get(pin) for pin in _PINS} == {pin: stored[pin] for pin in _PINS}
            for step, stored, keep in zip(migrated["steps"], stored_steps, pinned, strict=True)
            if not keep
        )
        if (
            not kept
            or len(compiled["steps"]) != len(stored_steps)
            or _with_live_arguments(compiled, pinned, schemas)
            != _with_live_arguments(migrated, pinned, schemas)
        ):
            failed.append(entry["id"])

    assert failed == []
    assert version_1_sums
    assert {
        source.get("identity", {}).get("identity_version")
        for entry in version_1_sums
        for source in entry["plan"]["workflow"]["sources"]
    } == {"spec1"}


# --- what migration keeps --------------------------------------------------------


def test_a_stored_plan_submits_the_requirements_it_was_approved_with() -> None:
    """A share is worked out in current prices, and one whose amounts were approved and read in
    constant prices stays the work its run was admitted as."""
    moved = []
    for entry in _CORPUS:
        plan = Plan.model_validate(entry["plan"])
        approved = plan.approve(at=datetime(2026, 11, 30, tzinfo=UTC))
        work = approved_work(approved, approver=_PRINCIPAL, conversation_id=_CONVERSATION)
        assert isinstance(work, ApprovedWork)
        stated = tuple(
            requirement
            for requirement in approved.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
        )
        if work.submission.requirements != stated:
            moved.append(entry["id"])

    assert _CORPUS
    assert moved == []


def test_a_captured_plan_keeps_its_legacy_revision() -> None:
    failed = [
        entry["id"]
        for entry in _CORPUS
        if legacy_revision(entry["plan"]) != entry["revision"]
        or legacy_revision(json.dumps(entry["plan"])) != entry["revision"]
    ]

    assert failed == []


def test_a_stored_plan_accepting_a_provider_difference_keeps_the_revision_it_was_stored_under() -> (
    None
):
    found = _requirement_of("comparison")
    assert found is not None
    entry, index = found
    accepting = copy.deepcopy(entry["plan"])
    accepting["evidence_requirements"][index]["accept_provider_difference"] = True
    # The content its writer hashed: the flag held only once set.
    content = revision_content(
        Plan.model_validate(entry["plan"]), exclude={"status", "approved_revision", "approved_at"}
    )
    content["evidence_requirements"][index]["accept_provider_difference"] = True

    assert legacy_revision(accepting) == hashlib.sha256(rfc8785.dumps(content)).hexdigest()
    assert legacy_revision(accepting) != entry["revision"]


@pytest.mark.parametrize("kind", ["comparison", "sum_of", "share_of", "quotient_of"])
def test_a_retired_provider_flag_at_its_default_keeps_the_revision(kind: str) -> None:
    found = _requirement_of(kind)
    assert found is not None, kind
    entry, index = found
    entry["plan"]["evidence_requirements"][index]["accept_provider_difference"] = False

    assert legacy_revision(entry["plan"]) == entry["revision"]


def _old_shapes() -> list[tuple[str, dict[str, Any]]]:
    """Captured plans rewritten to hold the default an earlier release's field held."""
    shapes = []
    across = _requirement_of("dataset")
    assert across is not None
    entry, index = across
    assert entry["plan"]["evidence_requirements"][index]["across"] == []
    entry["plan"]["evidence_requirements"][index]["across"] = None
    shapes.append(("DatasetRequirement.across", entry))
    entry = _entry(_IDS[0])
    source = entry["plan"]["workflow"]["sources"][0]
    assert "bound_refs" not in source
    source["bound_refs"] = {}
    shapes.append(("SelectedSource.bound_refs", entry))
    entry = _entry(_IDS[0])
    entry["plan"]["workflow"]["sources"][0]["pinned"] = None
    shapes.append(("SelectedSource.pinned", entry))
    return shapes


@pytest.mark.parametrize(("field", "entry"), _old_shapes(), ids=[f for f, _ in _old_shapes()])
def test_a_field_at_an_earlier_releases_default_keeps_the_revision(
    field: str, entry: dict[str, Any]
) -> None:
    assert legacy_revision(entry["plan"]) == entry["revision"], field


def test_migration_rewrites_only_the_tool_names_and_a_second_pass_changes_nothing() -> None:
    for entry in _CORPUS:
        raw = entry["plan"]
        migrated = migrate_plan(raw)

        assert migrated["evidence_requirements"] == raw["evidence_requirements"], entry["id"]
        assert migrated["decisions"] == raw["decisions"], entry["id"]
        assert {**migrated, "workflow": None} == {**raw, "workflow": None}, entry["id"]
        assert {**migrated["workflow"], "steps": None} == {
            **raw["workflow"],
            "steps": None,
        }, entry["id"]
        for legacy, step in zip(
            raw["workflow"]["steps"], migrated["workflow"]["steps"], strict=True
        ):
            assert step == {**_without_tool(legacy), "op": legacy["tool"]["name"]}
            assert migrate_step(legacy) == step
        assert migrate_plan(migrated) == migrated, entry["id"]
        assert migrate_plan(json.dumps(raw)) == migrated, entry["id"]


def test_each_frozen_tool_still_live_runs_on_its_frozen_server() -> None:
    # A retired tool leaves the live surface and stays in the frozen table.
    frozen = legacy_steps._LEGACY_SERVERS
    live = {name: schema.server for name, schema in _live_schemas().items() if name in frozen}

    assert live
    assert {name: frozen[name] for name in live} == live


# --- the frozen shapes ---------------------------------------------------------------


def _members(annotation: object) -> list[object]:
    """`annotation` without its aliases, `Annotated` wrappers and unions."""
    while isinstance(annotation, TypeAliasType):
        annotation = annotation.__value__
    origin = get_origin(annotation)
    if origin is Annotated:
        return _members(get_args(annotation)[0])
    if isinstance(annotation, UnionType) or origin is Union:
        return [member for arg in get_args(annotation) for member in _members(arg)]
    return [annotation]


def _models(annotation: object) -> list[type[BaseModel]]:
    return [m for m in _members(annotation) if isinstance(m, type) and issubclass(m, BaseModel)]


def _live_shape(annotation: object) -> str | None:
    """The shape `legacy_steps._SHAPES` writes for a field declared as `annotation`."""
    if models := _models(annotation):
        return "|".join(model.__name__ for model in models)
    for member in _members(annotation):
        origin, args = get_origin(member), get_args(member)
        if not isinstance(origin, type) or not args:
            continue
        if issubclass(origin, Mapping) and len(args) == 2:
            inner = _live_shape(args[1])
            return None if inner is None else "{" + inner + "}"
        if issubclass(origin, Sequence) and not issubclass(origin, str):
            inner = _live_shape(args[0])
            return None if inner is None else "[" + inner + "]"
    return None


def _live_models() -> list[type[BaseModel]]:
    """Every model a stored plan, submission or run record holds today."""
    found: list[type[BaseModel]] = []
    pending = [Plan, Submission, RunRecord, *_models(RunOutcome)]
    while pending:
        model = pending.pop()
        if model in found:
            continue
        found.append(model)
        for field in model.model_fields.values():
            for member in _members(field.annotation):
                pending.extend(_models(member))
                pending.extend(m for arg in get_args(member) for m in _models(arg))
    return found


def _shape_names(shape: str) -> set[str]:
    return set(shape.strip("[]{}").split("|"))


def _frozen_shape_holds(held: str | None, live: str | None) -> bool:
    """Whether a frozen field shape names every model the live one names."""
    if live is None or held is None:
        return live is None and held is None
    same_container = held[0] + held[-1] == live[0] + live[-1]
    return same_container and _shape_names(live) <= _shape_names(held)


def _literals(annotation: object) -> set[object]:
    """The values the `Literal` types in `annotation` allow, as stored JSON holds them."""
    return {
        value.value if isinstance(value, Enum) else value
        for member in _members(annotation)
        if get_origin(member) is Literal
        for value in get_args(member)
    }


def test_the_frozen_shapes_hold_every_live_model_field_and_default() -> None:
    # A field a live model drops stays frozen; one it adds must be frozen too.
    shapes, tags, when_set = legacy_steps._SHAPES, legacy_steps._TAGS, legacy_steps._WHEN_SET
    models = _live_models()
    unioned = {model.__name__ for model in _models(RunOutcome)}
    for model in models:
        for field in model.model_fields.values():
            shape = _live_shape(field.annotation)
            if shape is not None and "|" in shape:
                unioned |= _shape_names(shape)
    missing = []
    for model in models:
        frozen = shapes.get(model.__name__, {})
        for name, field in model.model_fields.items():
            key = (model.__name__, name)
            if name not in frozen or not _frozen_shape_holds(
                frozen[name], _live_shape(field.annotation)
            ):
                missing.append((*key, "shape"))
            if any(item is HASHED_WHEN_SET for item in field.metadata) and (
                key not in when_set
                or when_set[key] != to_jsonable_python(field.get_default(call_default_factory=True))
            ):
                missing.append((*key, "default"))
            literals = _literals(field.annotation)
            if model.__name__ in unioned and not literals <= set(
                tags.get(model.__name__, {}).get(name, ())
            ):
                missing.append((*key, "tag"))

    assert missing == []


def test_the_migration_reads_no_live_model() -> None:
    first_party = ("analysis_mcp", "data_mcp", "dfo_", "harness")
    imported = {
        (node.module, alias.name)
        for node in ast.walk(ast.parse(Path(legacy_steps.__file__).read_text()))
        if isinstance(node, ast.ImportFrom) and node.module is not None
        for alias in node.names
        if node.module.startswith((*first_party, "pydantic"))
    }

    assert imported == {("pydantic", "JsonValue")}


# --- verifying a stored run's key and digest -------------------------------------


_PRINCIPAL = "user-1"
_CONVERSATION = "conversation-1"


def _stored_run(
    entry: dict[str, Any], *, conversation_id: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The plan, submission and run record a run of `entry`'s plan stores under ledger
    conversation id `conversation_id`, as JSON."""
    approved = Plan.model_validate(entry["plan"]).approve(at=datetime(2026, 11, 30, tzinfo=UTC))
    work = approved_work(approved, approver=_PRINCIPAL, conversation_id=conversation_id)
    assert isinstance(work, ApprovedWork)
    record = run_candidate(
        work.submission,
        authorisation=work.authorisation,
        idempotency_key=work.idempotency_key,
        now=datetime(2026, 11, 30, 1, tzinfo=UTC),
    )
    return (
        json.loads(approved.model_dump_json()),
        json.loads(json.dumps(submission_content(work.submission))),
        record.model_dump(mode="json"),
    )


def _a_stored_run() -> dict[str, Any]:
    return _stored_run(
        _first_entry_naming("sum_of"),
        conversation_id=ledger_conversation_id(_PRINCIPAL, _CONVERSATION),
    )[2]


def test_a_stored_runs_key_and_digest_are_recomputed_from_its_legacy_rows() -> None:
    conversation_id = ledger_conversation_id(_PRINCIPAL, _CONVERSATION)
    plan, submission, record = _stored_run(
        _first_entry_naming("sum_of"), conversation_id=conversation_id
    )

    assert legacy_revision(plan) == record["authorisation"]["approved_revision"]
    assert legacy_digest(record, submission) == record["submission_digest"]
    key = record["idempotency_key"]
    assert legacy_key(record, principal=_PRINCIPAL, conversation_id=conversation_id) == key
    altered = {**record, "idempotency_key": key[:-1] + ("0" if key[-1] != "0" else "1")}
    assert (
        legacy_key(altered, principal=_PRINCIPAL, conversation_id=conversation_id)
        != altered["idempotency_key"]
    )
    assert (
        legacy_key(record, principal=_PRINCIPAL, conversation_id=f"{conversation_id}-other") != key
    )
    altered_submission = copy.deepcopy(submission)
    altered_submission["workflow"]["steps"][0]["args"]["spec_id"] = "spec_" + "0" * 32
    assert legacy_digest(record, altered_submission) != record["submission_digest"]


def test_a_run_under_a_request_authorisation_has_its_key_recomputed() -> None:
    conversation_id = ledger_conversation_id(_PRINCIPAL, _CONVERSATION)
    _, submission, record = _stored_run(
        _first_entry_naming("sum_of"), conversation_id=conversation_id
    )
    at = datetime(2026, 10, 13, 16, tzinfo=UTC)
    record["authorisation"] = RequestAuthorisation(
        source_policy=SourcePolicy.model_validate(record["authorisation"]["source_policy"]),
        expires_at=at + timedelta(minutes=10),
        task="Total aid to Ethiopia",
        recipe_id="total_of_two",
        recipe_revision="r3",
        graph_digest=record["submission_digest"],
        limits={"steps": 8, "concurrent_steps": 2},
        parameter_origins={},
        at=at,
    ).model_dump(mode="json")
    # The key the request writer stored: the principal's, for the recipe and digest.
    stored_key = idempotency_key(
        caller=_PRINCIPAL,
        conversation_id=conversation_id,
        task=f"direct:total_of_two:r3:{record['submission_digest']}",
    )

    assert legacy_digest(record, submission) == record["submission_digest"]
    assert legacy_key(record, principal=_PRINCIPAL, conversation_id=conversation_id) == stored_key
    assert legacy_key(record, principal="user-2", conversation_id=conversation_id) != stored_key


# Run keys computed once by `harness.pipeline.execution.ledger.idempotency_key`, one per kind of
# authorisation, for `_GOLDEN_CONVERSATION`.
_GOLDEN_CONVERSATION = "user-1/conversation-1"
_GOLDEN_KEYS = [
    pytest.param(
        {"kind": "plan_approval", "approver": "user-1", "approved_revision": "a" * 64},
        "plan:" + "a" * 64,
        "rk_3c01cba46c5f4f3c3dec6705ab21a995",
        id="plan_approval",
    ),
    pytest.param(
        {"kind": "request", "recipe_id": "total_of_two", "recipe_revision": "r3"},
        "direct:total_of_two:r3:" + "b" * 64,
        "rk_95e2309b5ded4bb78c7cc384964358b5",
        id="request",
    ),
]


@pytest.mark.parametrize(("authorisation", "task", "key"), _GOLDEN_KEYS)
def test_a_run_key_is_recomputed_by_its_writers_formula(
    authorisation: dict[str, Any], task: str, key: str
) -> None:
    record = {"authorisation": authorisation, "submission_digest": "b" * 64}

    assert legacy_key(record, principal="user-1", conversation_id=_GOLDEN_CONVERSATION) == key


@pytest.mark.parametrize(("authorisation", "task", "key"), _GOLDEN_KEYS)
def test_the_live_run_key_still_matches_the_frozen_formula(
    authorisation: dict[str, Any], task: str, key: str
) -> None:
    # A change to `idempotency_key` moves every stored run's key: the frozen formula
    # in `legacy_steps` keeps reading the old ones.
    del authorisation
    live = idempotency_key(caller="user-1", conversation_id=_GOLDEN_CONVERSATION, task=task)

    assert live == key


def test_a_run_under_an_unknown_authorisation_has_no_key() -> None:
    record = _a_stored_run()
    record["authorisation"]["kind"] = _SECRET

    with pytest.raises(UnreadablePlanError) as raised:
        legacy_key(record, principal=_PRINCIPAL, conversation_id=_CONVERSATION)

    assert (raised.value.path, raised.value.code) == (
        "authorisation.kind",
        UnreadableCode.UNKNOWN_AUTHORISATION,
    )
    assert _SECRET not in str(raised.value)


# --- run records ------------------------------------------------------------------


_FRAME = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "b" * 32}
_FAILURE = {"code": "needs_choice", "message": "pick one", "retry_mode": "never"}


def _outcomes(*, legacy: bool) -> list[dict[str, Any]]:
    """An accepted run's outcome and a stopped one holding every other tool holder."""

    def named(tool: str) -> dict[str, Any]:
        server = "data-mcp" if tool == "get_data" else "analysis-mcp"
        return {"tool": {"server": server, "name": tool}} if legacy else {"op": tool}

    def record(step_id: str, tool: str) -> dict[str, Any]:
        return {
            "step_id": step_id,
            **named(tool),
            "attempts": 1,
            "frame_ref": _FRAME,
            "digest": "d",
        }

    accepted = {
        "kind": "accepted",
        "revision": "r",
        "evidence": [],
        "steps": [record("read", "get_data"), record("total", "sum_of")],
        "results": {"total": _FRAME},
    }
    stopped = {
        "kind": "method_choice_needed",
        "revision": "r",
        "step_id": "total",
        **named("sum_of"),
        "code": "needs_choice",
        "candidates": ["a", "b"],
        "refusal": _FAILURE,
        "completed": [record("read", "get_data")],
        "also_stopped": [
            {
                "kind": "rediscovery_needed",
                "revision": "r",
                "step_id": "share",
                **named("share_of"),
                "requirement_id": "share",
                "spec_id": "spec_" + "c" * 32,
                "refusal": _FAILURE,
                "completed": [record("other", "sum_of")],
            },
            {
                "kind": "refused",
                "revision": "r",
                "refusal": "requirement_unmet",
                "detail": "no rows",
                "completed": [record("rank", "rank")],
            },
        ],
    }
    return [accepted, stopped]


def test_a_run_record_rewrites_every_tool_holder_and_nothing_else() -> None:
    record = _a_stored_run()

    for stored, wanted in zip(_outcomes(legacy=True), _outcomes(legacy=False), strict=True):
        outcome_from_json(stored)
        held = {**record, "outcome": stored}

        migrated = migrate_run_record(held)

        assert migrated == {**record, "outcome": wanted}
        assert migrate_run_record(migrated) == migrated
        assert migrate_run_record(json.dumps(held)) == migrated
    assert migrate_run_record(record) == record


def test_a_run_record_is_checked_for_depth_and_not_for_hashable_values() -> None:
    record = _a_stored_run()
    accepted = _outcomes(legacy=True)[0]
    accepted["results"] = {_LONE_SURROGATE: _FRAME}
    held = {**record, "outcome": accepted, "warnings": {"total": [{"value": math.nan}]}}

    migrated = migrate_run_record(held)

    assert migrated["outcome"]["steps"][1]["op"] == "sum_of"


# --- what neither shape reads ----------------------------------------------------


def _unreadable_plans() -> list[tuple[str, UnreadableCode, dict[str, Any] | str]]:
    base = _entry(_IDS[0])["plan"]
    base["question"] = _SECRET

    def with_step(**change: Any) -> dict[str, Any]:
        plan = copy.deepcopy(base)
        plan["workflow"]["steps"][0].update(change)
        return plan

    unnamed = with_step()
    del unnamed["workflow"]["steps"][0]["tool"]

    def with_op(op: Any) -> dict[str, Any]:
        plan = copy.deepcopy(unnamed)
        plan["workflow"]["steps"][0]["op"] = op
        return plan

    no_steps = copy.deepcopy(base)
    no_steps["workflow"]["steps"] = _SECRET
    surrogate_key = copy.deepcopy(base)
    surrogate_key["workflow"]["sources"][0]["entity_refs"] = {_LONE_SURROGATE: "x"}
    step = "workflow.steps[0]"
    code = UnreadableCode
    return [
        (
            f"{step}.tool.server",
            code.WRONG_SERVER,
            with_step(tool={"server": _SECRET, "name": "get_data"}),
        ),
        (
            f"{step}.tool.server",
            code.WRONG_SERVER,
            with_step(tool={"server": {}, "name": "get_data"}),
        ),
        (
            f"{step}.tool.server",
            code.WRONG_SERVER,
            with_step(tool={"server": [], "name": "get_data"}),
        ),
        (
            f"{step}.tool.server",
            code.WRONG_SERVER,
            with_step(tool={"server": "data-mcp", "name": "sum_of"}),
        ),
        (f"{step}.tool.name", code.UNKNOWN_TOOL, with_step(tool={"server": "data-mcp", "name": 7})),
        (
            f"{step}.tool.name",
            code.UNKNOWN_TOOL,
            with_step(tool={"server": "analysis-mcp", "name": "nope"}),
        ),
        (f"{step}.tool", code.BAD_TOOL, with_step(tool=_SECRET)),
        (f"{step}.op", code.NOT_STRING, with_op(7)),
        (f"{step}.op", code.UNKNOWN_TOOL, with_op("")),
        (f"{step}.op", code.UNKNOWN_TOOL, with_op(_SECRET)),
        (step, code.NO_SINGLE_NAME, with_step(op=_SECRET)),
        (step, code.NO_SINGLE_NAME, unnamed),
        (f"{step}.args[key]", code.NOT_CANONICAL, with_step(args={"limit": math.nan})),
        (f"{step}.args[key]", code.NOT_CANONICAL, with_step(args={"limit": 10**30})),
        ("question", code.NOT_CANONICAL, {**base, "question": _LONE_SURROGATE}),
        ("workflow.sources[0].entity_refs[key]", code.NOT_CANONICAL, surrogate_key),
        ("question", code.MISSING_FIELD, {k: v for k, v in base.items() if k != "question"}),
        ("workflow.steps", code.NOT_LIST, no_steps),
        ("workflow", code.NOT_OBJECT, {**base, "workflow": [_SECRET]}),
        ("", code.NOT_OBJECT, [_SECRET]),
        ("", code.NOT_JSON, json.dumps(base)[:-1]),
        ("", code.NOT_JSON, "[" * 100_000 + "]" * 100_000),
    ]


@pytest.mark.parametrize(
    ("path", "code", "plan"),
    _unreadable_plans(),
    ids=[f"{path or 'whole'}-{code}" for path, code, _ in _unreadable_plans()],
)
def test_an_unreadable_plan_names_a_path_and_a_code_and_none_of_its_text(
    path: str, code: UnreadableCode, plan: dict[str, Any] | str
) -> None:
    with pytest.raises(UnreadablePlanError) as raised:
        migrate_plan(plan)

    assert (raised.value.path, raised.value.code) == (path, code)
    assert _SECRET not in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None or raised.value.__suppress_context__


def _unhashable_plans() -> list[tuple[str, UnreadableCode, dict[str, Any]]]:
    def with_value(where: str, value: object, key: str = _SECRET) -> dict[str, Any]:
        plan = _entry(_IDS[0])["plan"]
        plan["question"] = _SECRET
        if where == "args":
            plan["workflow"]["steps"][0]["args"]["limit"] = value
        elif where == "refs":
            plan["workflow"]["sources"][0]["entity_refs"] = {key: value}
        else:
            plan["workflow"]["steps"][0][key] = value
        return plan

    return [
        ("workflow.steps[0].args[key]", UnreadableCode.NOT_CANONICAL, with_value("args", math.nan)),
        ("workflow.steps[0].args[key]", UnreadableCode.NOT_CANONICAL, with_value("args", 10**30)),
        (
            "workflow.sources[0].entity_refs[key]",
            UnreadableCode.NOT_CANONICAL,
            with_value("refs", math.inf),
        ),
        (
            "workflow.sources[0].entity_refs[key]",
            UnreadableCode.NOT_CANONICAL,
            with_value("refs", "x", key=_LONE_SURROGATE),
        ),
        (
            "workflow.steps[0].args[key]",
            UnreadableCode.NOT_CANONICAL,
            with_value("args", _LONE_SURROGATE),
        ),
        (
            "workflow.steps[0]",
            UnreadableCode.NOT_CANONICAL,
            with_value("undeclared", {"deep": math.nan}),
        ),
        (
            "workflow.steps[0]",
            UnreadableCode.NOT_CANONICAL,
            with_value("undeclared", "x", key=_LONE_SURROGATE),
        ),
    ]


@pytest.mark.parametrize(
    ("path", "code", "plan"),
    _unhashable_plans(),
    ids=[
        "nan",
        "10**30",
        "inf",
        "surrogate-key",
        "surrogate-value",
        "undeclared",
        "undeclared-key",
    ],
)
def test_a_plan_holding_a_value_canonical_json_refuses_has_no_legacy_revision(
    path: str, code: UnreadableCode, plan: dict[str, Any]
) -> None:
    with pytest.raises(UnreadablePlanError) as raised:
        legacy_revision(plan)

    assert (raised.value.path, raised.value.code) == (path, code)
    assert _SECRET not in str(raised.value)


def _deeply_stopped(depth: int) -> dict[str, Any]:
    outcome: dict[str, Any] = {"kind": "refused", "revision": "r", "refusal": "x", "detail": "d"}
    for _ in range(depth):
        outcome = {**outcome, "also_stopped": [outcome]}
    return outcome


@pytest.mark.parametrize(
    ("path", "outcome"),
    [
        ("outcome.kind", {"kind": {}}),
        ("outcome.kind", {"kind": []}),
        (
            "outcome.also_stopped[0].kind",
            {"kind": "refused", "also_stopped": [{"kind": [_SECRET]}]},
        ),
    ],
    ids=["kind-object", "kind-list", "nested-kind"],
)
def test_an_unreadable_run_record_names_a_path(path: str, outcome: dict[str, Any]) -> None:
    with pytest.raises(UnreadablePlanError) as raised:
        migrate_run_record({**_a_stored_run(), "outcome": outcome})

    assert (raised.value.path, raised.value.code) == (path, UnreadableCode.UNKNOWN_OUTCOME)
    assert _SECRET not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.parametrize(
    ("path", "holder"),
    [
        ("outcome.steps[1].op", ("steps", 1)),
        ("outcome.also_stopped[0].op", ("also_stopped", 0)),
    ],
    ids=["step-record", "stopped-at-a-step"],
)
def test_a_run_record_naming_an_unknown_op_is_unreadable(
    path: str, holder: tuple[str, int]
) -> None:
    accepted, stopped = _outcomes(legacy=False)
    outcome = accepted if holder[0] == "steps" else stopped
    outcome[holder[0]][holder[1]]["op"] = _SECRET

    with pytest.raises(UnreadablePlanError) as raised:
        migrate_run_record({**_a_stored_run(), "outcome": outcome})

    assert (raised.value.path, raised.value.code) == (path, UnreadableCode.UNKNOWN_TOOL)
    assert _SECRET not in str(raised.value)


def test_a_run_record_nested_too_deeply_is_refused_at_its_path() -> None:
    with pytest.raises(UnreadablePlanError) as raised:
        migrate_run_record({**_a_stored_run(), "outcome": _deeply_stopped(5_000)})

    assert raised.value.code is UnreadableCode.NESTS_TOO_DEEP
    assert raised.value.path.startswith("outcome.also_stopped[0].also_stopped[0]")


def test_a_plan_nested_too_deeply_is_refused_at_its_path() -> None:
    plan = _entry(_IDS[0])["plan"]
    nested: Any = 1
    for _ in range(300):
        nested = [nested]
    plan["workflow"]["steps"][0]["args"]["limit"] = nested

    for read in (lambda: migrate_plan(plan), lambda: legacy_revision(plan)):
        with pytest.raises(UnreadablePlanError) as raised:
            read()
        assert raised.value.code is UnreadableCode.NESTS_TOO_DEEP
        assert raised.value.path.startswith("workflow.steps[0].args[key][0][0]")


def test_a_step_is_read_against_the_step_model() -> None:
    step = copy.deepcopy(_entry(_IDS[0])["plan"]["workflow"]["steps"][0])
    step["args"]["limit"] = math.nan

    with pytest.raises(UnreadablePlanError) as raised:
        migrate_step(step)

    assert (raised.value.path, raised.value.code) == ("args[key]", UnreadableCode.NOT_CANONICAL)


def test_a_run_record_missing_a_field_every_record_holds_is_unreadable() -> None:
    record = _a_stored_run()
    del record["run_id"]

    with pytest.raises(UnreadablePlanError) as raised:
        migrate_run_record(record)

    assert (raised.value.path, raised.value.code) == ("run_id", UnreadableCode.MISSING_FIELD)


def test_an_unreadable_plan_error_survives_pickling() -> None:
    error = UnreadablePlanError("workflow.steps[0]", UnreadableCode.NOT_OBJECT, "is not an object")

    copied = pickle.loads(pickle.dumps(error))

    assert (copied.path, copied.code, str(copied)) == (error.path, error.code, str(error))


# --- the legacy call identity stays in one module --------------------------------


def _legacy_identity_sites(source: str) -> list[int]:
    """Lines of `source` that call `ToolId(` or read `.tool.server` or `.tool.name`."""
    sites = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "ToolId":
                sites.append(node.lineno)
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in {"server", "name"}
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "tool"
        ):
            sites.append(node.lineno)
    return sites


def test_the_migration_builds_and_reads_no_legacy_call_identity() -> None:
    # `harness.db.legacy_steps` reads stored `{server, name}` identities as JSON only.
    assert _legacy_identity_sites("ToolId(server='data-mcp', name='x')\nstep.tool.name") == [1, 2]
    assert _legacy_identity_sites(Path(legacy_steps.__file__).read_text()) == []
