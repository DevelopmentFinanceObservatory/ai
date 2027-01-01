"""Whether a set of arguments fits a tool's JSON Schema, and an analysis verb's op-spec.

A tool schema is untrusted input, so one that jsonschema rejects is reported as unusable rather than
raised part way through a check. An analysis verb also refuses arguments its JSON Schema admits,
such as a predicate stated twice, so `op_spec_errors` runs the verb's checks.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping
from typing import Final, cast

import rfc8785
from analysis_mcp.opspec.identity import OpSpecIdentityError, op_spec_hash_for
from analysis_mcp.opspec.types import Verb
from analysis_mcp.runner.verbs import (
    ArgumentsUnboundError,
    bind_arguments,
    build_op_spec,
    frame_ref_incomplete,
    op_spec_of,
)
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import JsonValue, ValidationError

from harness.pipeline.surface.frame_columns import ROLLING_PARAMETER
from harness.plan.terms.workflow import Workflow

# Any well-formed pair stands in for the frame a binding fills, since no op-spec check compares
# frames.
BOUND_FRAME: Final[dict[str, JsonValue]] = {
    "spec_id": "ops_" + "0" * 32,
    "content_version": "ocv_" + "0" * 32,
}

# Any well-formed population stands in until the populations walk states the step's, since no
# argument check compares populations.
BOUND_POPULATION: Final[tuple[JsonValue, ...]] = ({"spec_id": "spec_" + "0" * 32},)


def with_bound_population(arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A copy of `arguments`, with `BOUND_POPULATION` on a `rolling` that states no population."""
    rolling = arguments.get(ROLLING_PARAMETER)
    bound = dict(arguments)
    if isinstance(rolling, dict) and "population" not in rolling:
        bound[ROLLING_PARAMETER] = {
            **rolling,
            "population": copy.deepcopy(list(BOUND_POPULATION)),
        }
    return bound


def unusable_schema_reason(schema: Mapping[str, object]) -> str | None:
    try:
        Draft202012Validator.check_schema(dict(schema))
    except SchemaError as exc:
        return exc.message
    return None


def declared_parameters(schema: Mapping[str, object]) -> set[str]:
    """The argument names `schema` declares. Callers run `unusable_schema_reason` first, so
    jsonschema has already rejected any shape this cast would misread.
    """
    properties = cast(dict[str, object], schema.get("properties", {}))
    return set(properties)


def undeclared_parameters(names: Collection[str], schema: Mapping[str, object]) -> list[str]:
    return sorted(set(names) - declared_parameters(schema))


def literal_argument_errors(
    *,
    arguments: Mapping[str, object],
    schema: Mapping[str, object],
    bound: Collection[str] = (),
) -> list[str]:
    """Validate literal arguments against a usable `schema`, one message per error, in a stable
    order.

    `bound` names are held out of the payload and dropped from `required`: a value a binding fills
    at run time would fail every time, and so would demanding it.
    """
    validator = Draft202012Validator(_schema_not_requiring(schema, set(bound)))
    errors = sorted(
        validator.iter_errors(dict(arguments)),
        key=lambda error: (list(map(str, error.absolute_path)), error.message),
    )
    messages: list[str] = []
    for error in errors:
        location = "/".join(str(part) for part in error.absolute_path)
        messages.append(f"{location}: {error.message}" if location else error.message)
    return messages


def _schema_not_requiring(schema: Mapping[str, object], bound: set[str]) -> dict[str, object]:
    """The entries in `properties` stay: they constrain only the keys a payload has, and a bound
    argument is held out of it.
    """
    parameters = copy.deepcopy(dict(schema))
    required = cast(list[str], parameters.get("required", []))
    parameters["required"] = [name for name in required if name not in bound]
    return parameters


def op_spec_errors(
    *, tool: str, arguments: Mapping[str, object], bound: Collection[str] = ()
) -> list[str]:
    """Why analysis-mcp's `tool` refuses `arguments` before it calls the analysis runner, one
    message per error, read through the tool's checks. Empty for a tool that is no verb.

    The `anchor_key` check is left out, since the compiler never writes the key. Each `bound`
    argument is a frame a binding fills at run time.
    """
    if tool not in Verb:
        return []
    document = {**arguments, **dict.fromkeys(bound, BOUND_FRAME)}
    try:
        bound_arguments = bind_arguments(tool, **document)
        if (incomplete := frame_ref_incomplete(bound_arguments)) is not None:
            return [incomplete.message]
        op_spec_hash_for(build_op_spec(tool, bound_arguments))
    except ValidationError as exc:
        return validation_messages(exc)
    except (ArgumentsUnboundError, OpSpecIdentityError, rfc8785.CanonicalizationError) as exc:
        return [str(exc)]
    return []


def step_verb(op: str, arguments: Mapping[str, object], *, bound: Collection[str] = ()) -> str:
    """The verb a call of `op` computes: `compare` with `operation="sum"` computes `sum_of`, and
    `share_of` with `operation="quotient"` computes `quotient_of`.

    `op` itself for arguments the verb refuses, such as a plan an earlier release stored, so a
    reader of the verb never stops a run.
    """
    if op not in Verb:
        return op
    try:
        return str(op_spec_of(op, {**arguments, **dict.fromkeys(bound, BOUND_FRAME)}).verb)
    except (KeyError, ArgumentsUnboundError, ValidationError):
        return op


def step_verbs(workflow: Workflow | None) -> dict[str, str]:
    if workflow is None:
        return {}
    return {
        step.id: step_verb(step.tool.name, step.args, bound=step.bindings)
        for step in workflow.steps
    }


def validation_messages(exc: ValidationError) -> list[str]:
    return [f"{'/'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()]
