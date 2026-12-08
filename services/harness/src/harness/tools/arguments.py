"""Validation of the orchestrator's tool arguments, and the refusals and next steps a refused argument or search reading earns."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import Any, get_type_hints

from pydantic import TypeAdapter, ValidationError

from harness.pipeline.contracts import HarnessCode
from harness.tools.budgets import budgets, failed, used
from harness.tools.call import OrchestratorCall
from harness.tools.texts import (
    ANSWER_NOW,
    NEXT_STEP_YEAR_UNAVAILABLE,
    NEXT_STEPS,
)
from harness.turn.slots.budgets import count_call

logger = logging.getLogger(__name__)


@functools.cache
def _adapter(annotation: Any) -> TypeAdapter[Any]:
    return TypeAdapter(annotation)


# A correction for a known mistake, appended to the problem it names. Keyed by
# the pydantic error type and the location with list indices as `*`.
type ArgumentHints = Mapping[tuple[str, str], str]

SEARCH_ARGUMENT_HINTS: ArgumentHints = {
    ("extra_forbidden", "parts.*.role"): (
        'role goes on each entity in entities, e.g. {"text": "Kenya", "role": "to"}'
    ),
}


def _argument_problems(
    name: str, exc: ValidationError, hints: ArgumentHints
) -> list[tuple[dict[str, str], str]]:
    """Each of `exc`'s errors as its `{"loc", "type"}` entry and its line of
    prose (`<loc>: <msg>`, then any hint), without the input."""
    problems = []
    for error in exc.errors(include_url=False):
        steps = (name, *error["loc"])
        loc = ".".join(str(step) for step in steps)
        shape = ".".join("*" if isinstance(step, int) else str(step) for step in steps)
        line = f"{loc}: {error['msg']}"
        if hint := hints.get((error["type"], shape)):
            line += f" ({hint})"
        problems.append(({"loc": loc, "type": error["type"]}, line))
    return problems


def raised_answer(tool: str, error: Exception) -> dict[str, Any]:
    """The answer to `tool` raising `error`: the tool's name and the exception's
    class, under the code `raised`, so a tool that breaks costs the model one
    tool result and the turn goes on. The exception's message stays out of the
    answer, since it can carry internal URLs or data."""
    failure = type(error).__name__
    return failed(
        HarnessCode.RAISED,
        f"{tool} failed inside DFO ({failure}). Do not repeat this call. {ANSWER_NOW}",
    )


def invalid_arguments(
    call: OrchestratorCall, name: str, problems: Sequence[tuple[dict[str, str], str]]
) -> dict[str, Any]:
    """Return argument problems, bounded by the turn's invalid-call budget."""
    spent = used(call, "invalid_arguments")
    if spent >= budgets(call)["invalid_arguments"]:
        return failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"{name}: {spent} call(s) this turn had invalid arguments, the limit. {ANSWER_NOW}",
        )
    count_call(call.state, "invalid_arguments")
    return {
        **failed(
            HarnessCode.TOOL_ARGUMENTS_INVALID,
            f"{name}: {'; '.join(line for _, line in problems)}. "
            "Correct these arguments and call again.",
        ),
        "invalid": [entry for entry, _ in problems],
    }


_RETRY_STATUSES = frozenset({"no_data", "unsupported"})


def _next_step(reading: Mapping[str, Any]) -> str | None:
    """The `next_step` of a part `reading` Search found no data for or could
    not support, for a cause named in `harness.tools.texts.NEXT_STEPS`. None for any
    other reading. A window outside the data's years is the step a part with a
    `year_unavailable` departure takes, whatever its reason."""
    if reading.get("status") not in _RETRY_STATUSES:
        return None
    departures = reading.get("departures") or ()
    if any(
        isinstance(departure, Mapping) and departure.get("code") == "year_unavailable"
        for departure in departures
    ):
        return NEXT_STEP_YEAR_UNAVAILABLE
    return NEXT_STEPS.get(str(reading.get("reason")))


def add_next_steps(readings: Sequence[dict[str, Any]]) -> None:
    """Add `next_step` to each of `readings` `_next_step` names one for."""
    for reading in readings:
        if step := _next_step(reading):
            reading["next_step"] = step


def validated_arguments(
    tool: FunctionType, *, hints: ArgumentHints | None = None
) -> Callable[..., Any]:
    """`tool` wrapped to validate every argument but `call` before it runs.

    The orchestrator hands a tool the model's arguments as parsed JSON, whatever
    the annotations say (`harness.agents.orchestrator.agent`). A call that lacks a required
    argument is answered first, one `{"loc": <name>, "type": "missing"}` entry
    per missing argument. The wrapper validates the rest with pydantic and calls
    `tool` with the validated values. If any fail, it returns the problems as
    `{"error": <prose>, "invalid": [{"loc", "type"}, ...]}` under the code
    `tool_arguments_invalid`, with `hints` appended to the prose of the
    problems they match, and does not call `tool`. Rejected calls count
    against `BUDGETS["invalid_arguments"]`; past it the reply is the error
    alone, under `tool_budget_spent`. A tool with no model arguments is
    returned as is.
    """
    signature = inspect.signature(tool)
    annotations = get_type_hints(tool, include_extras=True)
    adapters = {
        name: _adapter(annotations[name]) for name in signature.parameters if name != "call"
    }
    if not adapters:
        return tool
    required = tuple(
        name
        for name, parameter in signature.parameters.items()
        if name in adapters and parameter.default is inspect.Parameter.empty
    )

    def bind(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> inspect.BoundArguments | dict[str, Any]:
        """The call's arguments, validated, or the error the model is given."""
        bound = signature.bind_partial(*args, **kwargs)
        if missing := [name for name in required if name not in bound.arguments]:
            logger.warning("orchestrator %s: missing %s", tool.__name__, ", ".join(missing))
            return invalid_arguments(
                bound.arguments["call"],
                tool.__name__,
                [({"loc": name, "type": "missing"}, f"{name}: Field required") for name in missing],
            )
        problems: list[tuple[dict[str, str], str]] = []
        for name, value in bound.arguments.items():
            if name not in adapters:
                continue
            try:
                bound.arguments[name] = adapters[name].validate_python(value)
            except ValidationError as exc:
                logger.warning("orchestrator %s: invalid %s: %s", tool.__name__, name, exc)
                problems += _argument_problems(name, exc, hints or {})
        if not problems:
            return bound
        return invalid_arguments(bound.arguments["call"], tool.__name__, problems)

    if inspect.iscoroutinefunction(tool):

        @functools.wraps(tool)
        async def checked_async(*args: Any, **kwargs: Any) -> Any:
            bound = bind(args, kwargs)
            if isinstance(bound, dict):
                return bound
            return await tool(*bound.args, **bound.kwargs)

        return checked_async

    @functools.wraps(tool)
    def checked(*args: Any, **kwargs: Any) -> Any:
        bound = bind(args, kwargs)
        if isinstance(bound, dict):
            return bound
        return tool(*bound.args, **bound.kwargs)

    return checked
