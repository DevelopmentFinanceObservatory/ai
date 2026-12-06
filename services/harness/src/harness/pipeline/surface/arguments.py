"""Does a set of arguments fit a tool's own JSON Schema, and an analysis verb's op-spec?

A tool schema is untrusted input, so one that jsonschema itself rejects is
reported as unusable rather than raising from inside the library part way
through a check, following analysis-mcp's own rule that every failure at a
tool boundary becomes a typed refusal.

A bound argument -- one a `Binding` fills at run time -- is held out of the
literal check and dropped from the schema's `required` list: a value the plan
cannot know yet would fail every time, and demanding it would fail every time
too. `undeclared_parameters` covers what can be checked about a bound
argument now, which is whether the tool declares it at all.

An analysis-mcp verb also refuses some arguments its JSON Schema admits (a
predicate stated twice, for one) as `op_spec_invalid`. `op_spec_errors` runs
the verb's own op-spec checks, so every such call is refused here.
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

# The frame a binding fills at run time, as `op_spec_errors` and
# `harness.pipeline.compilation.rolling` read it. Any well-formed pair stands in, since no op-spec
# check compares frames.
BOUND_FRAME: Final[dict[str, JsonValue]] = {
    "spec_id": "ops_" + "0" * 32,
    "content_version": "ocv_" + "0" * 32,
}

# The population a rolling step is checked and read with before the populations
# walk states its own (`harness.pipeline.compilation.rolling.group_populations`). Any well-formed
# population stands in, since no argument check compares populations.
BOUND_POPULATION: Final[tuple[JsonValue, ...]] = ({"spec_id": "spec_" + "0" * 32},)


def with_bound_population(arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A new dict of `arguments`, with a copy of `BOUND_POPULATION` on a `rolling` that
    states no population."""
    rolling = arguments.get(ROLLING_PARAMETER)
    bound = dict(arguments)
    if isinstance(rolling, dict) and "population" not in rolling:
        bound[ROLLING_PARAMETER] = {
            **rolling,
            "population": copy.deepcopy(list(BOUND_POPULATION)),
        }
    return bound


def unusable_schema_reason(schema: Mapping[str, object]) -> str | None:
    """Return why `schema` is not valid JSON Schema, or `None` if it is."""
    try:
        Draft202012Validator.check_schema(dict(schema))
    except SchemaError as exc:
        return exc.message
    return None


def declared_parameters(schema: Mapping[str, object]) -> set[str]:
    """Return the argument names `schema` declares.

    Absent `properties` means a tool that declares no arguments. Callers run
    `unusable_schema_reason` first, so jsonschema has already rejected any
    shape this cast would misread.
    """
    properties = cast(dict[str, object], schema.get("properties", {}))
    return set(properties)


def undeclared_parameters(names: Collection[str], schema: Mapping[str, object]) -> list[str]:
    """Return the names in `names` that `schema` does not declare, sorted."""
    return sorted(set(names) - declared_parameters(schema))


def literal_argument_errors(
    *,
    arguments: Mapping[str, object],
    schema: Mapping[str, object],
    bound: Collection[str] = (),
) -> list[str]:
    """Validate literal arguments against `schema`, holding `bound` ones out.

    Args:
        arguments: The literal arguments to validate.
        schema: The tool's own `inputSchema`, already known to be usable.
        bound: Argument names a binding fills at run time. They are held out
            of the payload and dropped from `required`.

    Returns:
        One message per error, sorted by the argument's location and then the
        message, so two runs report the same sequence.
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
    """Return `schema` with `bound` arguments dropped from `required`.

    Their entries in `properties` stay: `properties` constrains only the keys
    a payload actually carries, and a bound argument is held out of the
    payload, so its subschema never applies either way.
    """
    parameters = copy.deepcopy(dict(schema))
    required = cast(list[str], parameters.get("required", []))
    parameters["required"] = [name for name in required if name not in bound]
    return parameters


def op_spec_errors(
    *, tool: str, arguments: Mapping[str, object], bound: Collection[str] = ()
) -> list[str]:
    """Why analysis-mcp's `tool` refuses `arguments` before it calls the analysis
    runner, one message per error.

    Binds `arguments` as the tool binds them (`analysis_mcp.runner.verbs.bind_arguments`),
    refuses a frame argument naming an id other than a `spec_` id alone as the tool
    does (`analysis_mcp.runner.verbs.frame_ref_incomplete`), and builds the op-spec the tool
    itself builds (`analysis_mcp.runner.verbs.build_op_spec`), then mints its
    `op_spec_hash` (`analysis_mcp.opspec.identity.op_spec_hash_for`), whose identity step
    refuses an array member stated twice. The `anchor_key`
    check is left out, since the compiler never writes the key. A `compare`
    call's `on` runs from the left side, so an issue names the sides the tool's
    own refusal names. An argument the tool does not take, or a required one left
    out, is refused as its signature refuses it. Each `bound` argument is a frame
    a binding fills at run time. Empty for a tool that is no verb.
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
    """The verb a call of `op` with `arguments` computes, as its op-spec names it
    (`analysis_mcp.runner.verbs.op_spec_of`): `compare` with `operation="sum"` computes
    `sum_of`, and `share_of` with `operation="quotient"` computes `quotient_of`. Each
    `bound` argument is a frame a binding fills at run time.

    `op` itself for an op that is no verb, and for arguments the verb's signature or
    op-spec refuses, such as a plan an earlier release stored, so a reader of the
    verb never stops a run.
    """
    if op not in Verb:
        return op
    try:
        return str(op_spec_of(op, {**arguments, **dict.fromkeys(bound, BOUND_FRAME)}).verb)
    except (KeyError, ArgumentsUnboundError, ValidationError):
        return op


def step_verbs(workflow: Workflow | None) -> dict[str, str]:
    """The verb each step of `workflow` computes, by step id (`step_verb`): a `compare`
    adding its sides computes `sum_of`. A step whose op is no verb maps to its op."""
    if workflow is None:
        return {}
    return {
        step.id: step_verb(step.tool.name, step.args, bound=step.bindings)
        for step in workflow.steps
    }


def validation_messages(exc: ValidationError) -> list[str]:
    """One message per error of `exc`, each its location and what it refuses."""
    return [f"{'/'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()]
