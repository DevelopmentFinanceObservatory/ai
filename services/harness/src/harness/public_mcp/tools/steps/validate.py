"""The `run_steps` plan: its models and the checks that refuse a malformed plan."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.mcp.refusal_result import refusal_result
from fastmcp.tools.base import ToolResult
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaError

from harness.public_mcp.catalogue import CHART, Catalogue, discriminator, frame_pair, trim
from harness.public_mcp.ops.refusals import stamped

RUN_STEPS = "run_steps"
MAX_STEPS = 12
# The arguments that name a frame, in any op. `chart`'s `show` names one too, the
# ranked result whose members it draws, or lists the values to draw (`_VALUES_OR_FRAME`).
FRAME_ARGUMENTS = (
    "frame_ref",
    "right_frame_ref",
    "denominator_frame_ref",
    "whole_frame_ref",
    "show",
)
# The frame arguments a list of values may stand in for, which passes as it is.
_VALUES_OR_FRAME = frozenset({"show"})

_STEP_ID = re.compile(r"^[a-z][a-z0-9_]{0,15}$")
_STEP_KEYS = frozenset({"id", "op", "args", "frame_ref"})
GOAL = "goal"
# The keys a plan takes, in the order a `steps_invalid` refusal's `fix.accepted` lists.
_PLAN_KEYS = ("steps", "return", GOAL)
# What a resolved frame argument is checked as, so a step reference passes its op's
# schema.
_PLACEHOLDER = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
# The longest problem text and refusal message an answer carries. A step line's lead is
# the first `LEAD_CHARS` of its digest's first line, within which a digest header names
# what must reach it.
PROBLEM_CHARS = 300
# How many failing ops' schemas a `steps_invalid` refusal shows.
_SCHEMAS_SHOWN = 2


# ----------------------------------------------------------------------------
# Validation


@dataclass(frozen=True)
class StepRef:
    """A frame argument naming an earlier step's output."""

    step: str


type FrameArgument = Mapping[str, str] | StepRef


@dataclass
class Plan:
    """A checked plan: its steps, with each step's frame arguments moved into `args`,
    the ids each step reads, and each frame argument as a pair or a `StepRef`."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    deps: list[set[str]] = field(default_factory=list)
    frames: list[dict[str, FrameArgument]] = field(default_factory=list)
    returns: list[str] = field(default_factory=list)


# The codes of a plan's problems. `request_invalid` is an invalid argument.
# `frame_ref_incomplete` is a frame the plan lacks, passed as less than the whole pair a
# result returned or asked of a `get_data` step, and is fixed by fetching the frame first.
# `op_unknown` is an op the server does not run.
REQUEST_INVALID = "request_invalid"
FRAME_REF_INCOMPLETE = "frame_ref_incomplete"
OP_UNKNOWN = "op_unknown"

# One problem of a plan. `step` is the step it is in, by its id, or as `steps[i]` when its
# id is malformed, repeated or a plan key, and `None` for the plan's own keys. `field` is
# the field within that step, or the plan's own key. `say` is what is wrong and `code` its
# code. A problem in a step whose op is known also names it (`op`).
type Problem = dict[str, Any]


def _step_where(step_id: object, index: int, by_place: Collection[str]) -> str:
    """The name a problem gives a step: its id when that is a valid id no plan key
    takes, else its place in the list."""
    named = isinstance(step_id, str) and _STEP_ID.match(step_id) and step_id not in by_place
    return step_id if named and isinstance(step_id, str) else f"steps[{index}]"


def _problem(at: str, say: str, *, step: str | None = None, code: str = REQUEST_INVALID) -> Problem:
    """One problem, `{step, field, say, code}`, its field `at`."""
    return {"step": step, "field": at, "say": say, "code": code}


def _where(found: Mapping[str, Any]) -> str:
    """Where a problem is, as one path of its step and its field."""
    step = found.get("step")
    return f"{step}.{found['field']}" if step else str(found["field"])


@dataclass(frozen=True, slots=True)
class _Fault:
    """What is wrong with one frame argument, and its code."""

    say: str
    code: str = REQUEST_INVALID


def validate_plan(
    arguments: Mapping[str, Any], *, catalogue: Catalogue, ops: Collection[str]
) -> tuple[Plan, list[Problem]]:
    """`arguments` as a `Plan`, and every problem found in them (`Problem`), each in a
    step also naming the `op` of that step when it is one. `ops` are the ops this server
    runs."""
    problems: list[Problem] = [
        _problem(key, f"run_steps takes {', '.join(sorted(_PLAN_KEYS))}")
        for key in arguments
        if key not in _PLAN_KEYS
    ]
    sent_steps = arguments.get("steps")
    if isinstance(sent_steps, list) and len(sent_steps) > MAX_STEPS:
        # Refused whole before any step is read, so the refusal stays one line long.
        problems.append(_problem("steps", f"{len(sent_steps)} steps; at most {MAX_STEPS}"))
        return Plan(), problems
    steps: list[dict[str, Any]] = (
        [s for s in sent_steps if isinstance(s, dict)] if isinstance(sent_steps, list) else []
    )
    if not steps or len(steps) != len(sent_steps or ()):
        problems.append(_problem("steps", "steps is a list of {id, op, args}"))
        return Plan(), problems
    plan = Plan()
    ids = Counter(step_id for step in steps if isinstance(step_id := step.get("id"), str))
    # A step whose id repeats, or reads as a plan key, is named by its place.
    by_place = {step_id for step_id, count in ids.items() if count > 1} | set(_PLAN_KEYS)
    seen: set[str] = set()
    charts: set[str] = set()
    for index, sent in enumerate(steps):
        step, step_problems = _checked_step(
            index,
            sent,
            catalogue=catalogue,
            ops=ops,
            earlier=seen,
            all_ids=set(ids),
            by_place=by_place,
        )
        problems.extend(step_problems)
        # A chart answers a component and no frame, so no step reads one as a frame.
        problems.extend(
            {
                **_problem(
                    f"args.{key}",
                    f"{frame.step} is a chart step, which returns no frame",
                    step=_step_where(step["id"], index, by_place),
                ),
                "op": step["op"],
            }
            for key, frame in step["_frames"].items()
            if isinstance(frame, StepRef) and frame.step in charts
        )
        if step["op"] == CHART and isinstance(step["id"], str):
            charts.add(step["id"])
        plan.steps.append(step)
        plan.frames.append(step.pop("_frames"))
        plan.deps.append({f.step for f in plan.frames[-1].values() if isinstance(f, StepRef)})
        if isinstance(step["id"], str):
            seen.add(step["id"])
    plan.returns, return_problems = _returns(arguments.get("return"), steps)
    problems.extend(return_problems)
    return plan, problems


def _checked_step(
    index: int,
    sent: Mapping[str, Any],
    *,
    catalogue: Catalogue,
    ops: Collection[str],
    earlier: set[str],
    all_ids: set[str],
    by_place: set[str],
) -> tuple[dict[str, Any], list[Problem]]:
    sent = {key: value for key, value in sent.items() if key != GOAL}
    step_id, op, args = sent.get("id"), sent.get("op"), sent.get("args")
    # A step's problems name it by its id, or by its place when the id cannot name it
    # alone.
    where = _step_where(step_id, index, by_place)
    if isinstance(args, dict):
        args = {key: value for key, value in args.items() if key != GOAL}
    step: dict[str, Any] = {"id": step_id, "op": op, "args": args, "_frames": {}}
    problems: list[Problem] = [
        _problem(key, "a step is {id, op, args}", step=where)
        for key in sent
        if key not in _STEP_KEYS
    ]
    if not isinstance(step_id, str) or not _STEP_ID.match(step_id):
        problems.append(_problem("id", "an id is a-z then up to 15 of a-z, 0-9, _", step=where))
    elif step_id in earlier:
        problems.append(_problem("id", f"duplicate id {step_id!r}", step=where))
    if op == "get_data":
        problems.append(
            {
                **_problem(
                    "op",
                    "get_data does not run inside a plan: call the get_data tool, read its "
                    "digest, then pass the frame it returns to the steps",
                    step=where,
                    code=FRAME_REF_INCOMPLETE,
                ),
                "op": op,
            }
        )
        return step, problems
    if not isinstance(op, str) or op not in ops:
        problems.append(
            _problem("op", f"{op!r} is not an op this server runs", step=where, code=OP_UNKNOWN)
        )
        return step, problems
    # Every problem of a step whose op this server runs names the op, so the refusal
    # shows its signature beside each.
    for found in problems:
        found["op"] = op
    if args is None and "frame_ref" in sent:
        args = {}
    if not isinstance(args, dict):
        problems.append({**_problem("args", "args is an object", step=where), "op": op})
        return step, problems
    if "frame_ref" in sent and "frame_ref" not in args:
        args = {"frame_ref": sent["frame_ref"], **args}
    step["args"] = args
    later = all_ids - earlier - ({step_id} if isinstance(step_id, str) else set())
    checked = dict(args)
    for key in FRAME_ARGUMENTS:
        if key not in args or (
            # A list of values, or none, as the `chart` tool takes them.
            key in _VALUES_OR_FRAME and (args[key] is None or isinstance(args[key], list))
        ):
            continue
        # The schema reads a placeholder pair, so a frame argument's problem is told once.
        checked[key] = dict(_PLACEHOLDER)
        resolved, fault = _frame_argument(args[key], earlier=earlier, later=later)
        if fault is not None:
            problems.append(
                {**_problem(f"args.{key}", fault.say, step=where, code=fault.code), "op": op}
            )
        elif resolved is not None:
            step["_frames"][key] = resolved
    problems.extend(
        {**found, "step": where, "op": op}
        for found in schema_problems(catalogue.op_schema(op), checked, prefix="args")
    )
    return step, problems


def _frame_argument(
    value: Any, *, earlier: set[str], later: set[str]
) -> tuple[FrameArgument | None, _Fault | None]:
    """A frame argument as a pair or a `StepRef`, or what is wrong with it."""
    if isinstance(value, str):
        return _named_frame(value, earlier=earlier, later=later)
    if not isinstance(value, dict):
        return None, _Fault("is neither an earlier step's id nor a frame a result returned")
    spec_id, content_version = value.get("spec_id"), value.get("content_version")
    if isinstance(spec_id, str) and spec_id in earlier | later:
        return None, _Fault(
            f"a step id is passed as a plain string: frame_ref={spec_id!r}, not {{spec_id: ...}}"
        )
    if isinstance(spec_id, str) and content_version is None:
        # Only a spec_ frame comes from get_data; a derived one only from the result
        # that returned it.
        return None, (
            _Fault(
                "a frame without its content_version would fetch inside the plan; call "
                "get_data and pass the frame it returns",
                FRAME_REF_INCOMPLETE,
            )
            if spec_id.startswith("spec_")
            else _named_frame(spec_id, earlier=set(), later=set())[1]
        )
    if (pair := frame_pair(value)) is not None:
        return pair, None
    return None, _Fault("is not a {spec_id, content_version} frame a result returned")


def _named_frame(
    value: str, *, earlier: set[str], later: set[str]
) -> tuple[StepRef | None, _Fault | None]:
    """A frame argument given as a string: an earlier step's id, or what is wrong with
    it."""
    if value in earlier:
        return StepRef(value), None
    if value in later:
        return None, _Fault(
            f"names step {value!r}, which comes later; a step reads only earlier steps"
        )
    if value.startswith("spec_"):
        return None, _Fault(
            f"{value} alone would fetch inside the plan; call get_data(spec_id={value!r}), "
            "read its digest, then pass the {spec_id, content_version} frame it returns",
            FRAME_REF_INCOMPLETE,
        )
    if value.startswith("ops_"):
        return None, _Fault(
            f"{value} alone names no frame; pass its whole {{spec_id, content_version}}",
            FRAME_REF_INCOMPLETE,
        )
    return None, _Fault("is neither an earlier step's id nor a frame a result returned")


def _returns(value: Any, steps: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[Problem]]:
    ids = [step.get("id") for step in steps]
    if value is None:
        last = ids[-1]
        return ([last] if isinstance(last, str) else []), []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return [], [_problem("return", "return is a list of step ids")]
    unknown = [v for v in value if v not in ids]
    if unknown:
        return [], [_problem("return", f"names no step: {', '.join(unknown)}")]
    return [v for v in value if isinstance(v, str)], []


def schema_problems(schema: Mapping[str, Any], args: Any, *, prefix: str) -> list[Problem]:
    """Every Draft 2020-12 error of `args` against `schema`, each a `request_invalid`
    `Problem` in no step, its field under `prefix`. A missing required argument's field
    names it, and so does each argument the schema does not take. A value matching none of a discriminated union's forms is reported against
    the form its discriminator names, or as an unknown discriminator value."""
    problems = []
    errors = Draft202012Validator(schema).iter_errors(args)
    for error in sorted(errors, key=lambda e: [str(part) for part in e.path]):
        path = prefix + "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}" for part in error.path
        )
        if (
            error.validator == "additionalProperties"
            and isinstance(error.instance, dict)
            and isinstance(error.schema, Mapping)
            and (unexpected := _unexpected(error.instance, error.schema))
        ):
            problems.extend(
                _problem(f"{path}.{key}".removeprefix("."), "is not an argument this takes")
                for key in unexpected
            )
            continue
        message = error.message
        if error.validator in ("anyOf", "oneOf") and error.context:
            path, message = _form_problem(error, path)
        if error.validator == "required" and isinstance(error.instance, dict):
            missing = [k for k in error.validator_value if k not in error.instance]
            if missing:
                path += f".{missing[0]}"
        problems.append(_problem(path.removeprefix("."), message[:PROBLEM_CHARS]))
    return problems


def _unexpected(instance: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """The keys of `instance` that `schema`, an object refusing additional properties,
    neither lists nor matches by pattern."""
    listed = schema.get("properties", {})
    patterns = list(schema.get("patternProperties", {}))
    return [
        key
        for key in instance
        if key not in listed and not any(re.search(pattern, key) for pattern in patterns)
    ]


def _form_problem(error: SchemaError, path: str) -> tuple[str, str]:
    found = discriminator(error.validator_value)
    instance = error.instance
    if found and isinstance(instance, dict):
        name, values = found
        given = instance.get(name)
        if given is not None and given not in values:
            return f"{path}.{name}", f"{name} must be one of {'|'.join(values)}; got {given!r}"
        if given in values:
            branch = values.index(given)
            own = [e for e in error.context or () if e.relative_schema_path[0] == branch]
            if own:
                first = min(own, key=lambda e: len(list(e.path)))
                return path, f"with {name}={given!r}: {first.message}"
    best = min(error.context or (), key=lambda e: len(list(e.path)))
    message = f"matches none of its forms; nearest: {best.message}"
    if found:
        message += f"; {found[0]} is one of {'|'.join(found[1])}"
    return path, message


def steps_invalid(problems: list[Problem], catalogue: Catalogue) -> ToolResult:
    """The `steps_invalid` refusal of a plan: every problem with its op's signature, and
    the schemas of the first `_SCHEMAS_SHOWN` failing ops."""
    failing: list[str] = []
    for problem in problems:
        op = problem.get("op")
        if isinstance(op, str) and op in catalogue.schemas:
            problem["signature"] = catalogue.signature(op)
            if op not in failing:
                failing.append(op)
    lines = "\n".join(f"{_where(p)}: {p['say']}" for p in problems)
    fix = {
        "problems": problems,
        "schemas": {op: trim(catalogue.op_schema(op)) for op in failing[:_SCHEMAS_SHOWN]},
    }
    return refusal_result(
        RefusalEnvelope(
            code="steps_invalid",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"The plan was not run: {len(problems)} problem(s).\n{lines}",
            fix=stamped({"fix": fix}, kind="tool", name=RUN_STEPS, accepted=_PLAN_KEYS)["fix"],
        )
    )
