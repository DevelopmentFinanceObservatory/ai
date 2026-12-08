"""Validation of the orchestrator's tool arguments, and the refusals and next steps a refused argument or search reading earns."""

from __future__ import annotations

import functools
import inspect
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import Any, Final, get_type_hints

from data_mcp.search.tool import SearchPart
from pydantic import TypeAdapter, ValidationError

from harness.pipeline.contracts import HarnessCode
from harness.plan.state.slot import SessionState, Slot, tuple_of, tuple_of_list
from harness.tools.budgets import budgets, failed, used
from harness.tools.call import OrchestratorCall
from harness.tools.texts import (
    ANSWER_NOW,
    NEXT_STEP_YEAR_UNAVAILABLE,
    NEXT_STEPS,
    RETRY_WITH_TEXT,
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


# The parts a `text` search ran for this turn, each as `_part_key` reads it,
# and `_TEXT_SEARCH_RAN` once any `text` search has run.
_TEXT_SEARCHED_KEY = "orchestrator:text_searched"
_TEXT_SEARCHED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    _TEXT_SEARCHED_KEY, load=tuple_of_list
)
_TEXT_SEARCH_RAN = "*"
# The parts this turn offered a `text` search (`retry_with_text`), each as
# `_part_key` reads it: a `text` search with one of these parts goes through
# Search's raw-text door (`text_offered`), written only by
# `offer_text_retries`.
_TEXT_OFFERED_KEY = "orchestrator:text_offered"
_TEXT_OFFERED_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    _TEXT_OFFERED_KEY, load=tuple_of_list
)
_RETRY_STATUSES = frozenset({"no_data", "unsupported"})
# The reason the instruction repairs with another parsed search first: `role`
# set on every name. A part refused for it is offered the `text` search from
# its second such refusal in a turn, under the measure it was sent with. A
# place the data does not hold is repaired by `next_step`.
_REPAIRED_FIRST = frozenset({"role_not_resolved"})


def _next_step(reading: Mapping[str, Any]) -> str | None:
    """The `next_step` of a part `reading` Search found no data for or could
    not support, for a cause the user's own words cannot repair. None for any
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


# The refusals for a `_REPAIRED_FIRST` reason seen this turn, each as the JSON
# of the part's measure, as `_words` reads it, and the reason.
_REFUSED_ONCE_KEY = "orchestrator:search_refused_once"
_REFUSED_ONCE_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    _REFUSED_ONCE_KEY, load=tuple_of
)


def _words(text: str) -> str:
    """`text` in lower case with each run of whitespace one space."""
    return " ".join(text.lower().split())


def _normalised(value: Any) -> Any:
    """`value`, a JSON value, with every string in it as `_words` reads it."""
    if isinstance(value, str):
        return _words(value)
    if isinstance(value, list):
        return [_normalised(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalised(item) for key, item in value.items()}
    return value


def _part_key(part: SearchPart) -> str:
    """`part` as `_TEXT_SEARCHED_KEY` holds it. That is the whole part as sent,
    every string as `_words` reads it, as canonical JSON, with its entities in
    the order of their own canonical JSON. Two parts that differ in any field
    other than wording, case and the order of their entities are two keys."""
    dumped = _normalised(part.model_dump(mode="json", exclude_none=True))
    if "entities" in dumped:
        dumped["entities"] = sorted(
            dumped["entities"], key=lambda entity: json.dumps(entity, sort_keys=True)
        )
    return json.dumps(dumped, sort_keys=True)


def _without_operations(key: Any) -> Any:
    """A stored part `key` without the `operations` a part carried before search
    dropped them, dumped as `_part_key` dumps. A `key` that is no JSON object
    (`_TEXT_SEARCH_RAN`, anything unparsable) comes back as it is."""
    if not isinstance(key, str):
        return key
    try:
        loaded = json.loads(key)
    except ValueError:
        return key
    if not isinstance(loaded, dict):
        return key
    loaded.pop("operations", None)
    return json.dumps(loaded, sort_keys=True)


def _stored_keys(slot: Slot[tuple[Any, ...], Sequence[Any]], state: SessionState) -> list[Any]:
    """The keys of `slot` as `_part_key` writes them now, so a key stored by a turn
    that began before `operations` left the part still matches."""
    return list(dict.fromkeys(_without_operations(key) for key in slot.read(state)))


def record_text_searched(state: SessionState, parts: Sequence[SearchPart]) -> None:
    """Record in the turn's `_TEXT_SEARCHED_KEY` that a `text` search ran, and
    for `parts`, the one part it was sent with or none."""
    searched = _stored_keys(_TEXT_SEARCHED_SLOT, state)
    added = [_part_key(part) for part in parts]
    if _TEXT_SEARCH_RAN not in searched:
        added.append(_TEXT_SEARCH_RAN)
    _TEXT_SEARCHED_SLOT.write(state, [*searched, *added])


def text_offered(state: SessionState, part: SearchPart) -> bool:
    """Whether this turn offered `part` a `text` search (`_TEXT_OFFERED_KEY`)."""
    return _part_key(part) in _stored_keys(_TEXT_OFFERED_SLOT, state)


def offer_text_retries(
    state: SessionState,
    parts: Sequence[SearchPart],
    readings: Sequence[dict[str, Any]],
    *,
    tied: bool,
) -> None:
    """Add `retry_with_text` to each of a parsed search's `readings` a search
    with the user's words may answer.

    When the readings are `tied` to the `parts` sent, by position, a reading
    whose part a `text` search already ran for this turn is offered none.
    When they are not, no reading is offered one once any `text` search has
    run this turn. A reading refused for a reason in `_REPAIRED_FIRST` is
    offered one only when a part with its measure was already refused for
    that reason this turn, so the parsed repair comes first. The parts offered
    one are recorded (`_TEXT_OFFERED_KEY`): the reading's own part when tied,
    else every part the search sent, since none is known to be its part."""
    searched = set(_stored_keys(_TEXT_SEARCHED_SLOT, state))
    untied_and_searched = not tied and _TEXT_SEARCH_RAN in searched
    keys = [_part_key(part) for part in parts] if tied else None
    due = list(_REFUSED_ONCE_SLOT.read(state))
    refused: list[str] = []
    offered: list[str] = []
    for index, reading in enumerate(readings):
        if reading.get("status") not in _RETRY_STATUSES or _next_step(reading):
            continue
        reason = reading.get("reason")
        if reason in _REPAIRED_FIRST:
            repair = json.dumps([_words(str(reading.get("variable") or "")), reason])
            refused.append(repair)
            if repair not in due:
                continue
        if untied_and_searched or (keys is not None and keys[index] in searched):
            continue
        reading["retry_with_text"] = RETRY_WITH_TEXT
        offered.extend([keys[index]] if keys is not None else map(_part_key, parts))
    if refused:
        _REFUSED_ONCE_SLOT.write(
            state, [*due, *(repair for repair in refused if repair not in due)]
        )
    if offered:
        held = _stored_keys(_TEXT_OFFERED_SLOT, state)
        _TEXT_OFFERED_SLOT.write(
            state,
            [
                *held,
                *(key for key in dict.fromkeys(offered) if key not in held),
            ],
        )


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
    annotations = get_type_hints(tool)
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
