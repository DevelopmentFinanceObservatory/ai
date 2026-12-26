"""The refusal of a verb over `/v2` frames, in the words of the call that was made.

dfo-apis refuses a derive by the step and member of the posted definition, whose inputs and
steps the compiler named and whose columns are a definition's words. `CallWords` says what those
are in the call: the argument a pointer was written from, and the frame, side or column each
name stands for. `common.reading.v2_refusals` words each cause with them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from string import Template
from typing import Any

from common.apis.derive import RowsOverCeiling
from common.apis.errors import ApisCallError
from common.apis.v2_problem import V2Problem
from common.apis.versions import (
    RETRY_AFTER_S,
    AnswerUnusable,
    BuildFailed,
    StillBuilding,
    VersionUnread,
)
from common.materialisation.frame_ref import FrameRef
from common.mcp.allowance import ALLOWANCE_EXHAUSTED, allowance_named
from common.mcp.refusal import (
    BUILD_OVER_ANONYMOUS_CAP,
    RetryMode,
    fenced_detail,
    relayed_problem,
)
from common.reading.v2_refusals import calculation_words, cause_words, quoted, search_again
from common.service.row_budget import ROW_BUDGET_RETRY_AFTER_S, RowBudgetExhausted
from dfo_analysis_engine.definition.lines import column_word
from dfo_frame_grammar.grammar import unit_cell_from_json, unit_cell_to_json

from analysis_mcp.derive.compile import Derive, DeriveRefusal, Reason
from analysis_mcp.derive.sources import Source, columns_of
from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.types import Verb
from analysis_mcp.opspec.units import unit_name

_SECOND_FRAMES = ("right_frame_ref", "denominator_frame_ref")
_ENTITIES = ("left_entity", "right_entity", "numerator_entity", "denominator_entity")

# The argument of each verb a step's member is written from. A frame, a filter and a period
# are read from the step itself (`CallWords.argument`).
_ARGUMENTS: Mapping[Verb, Mapping[str, str]] = {
    Verb.AGGREGATE: {
        "by": "group_by",
        "operation": "aggregation",
        "period": "group_by",
        "allow_sparse": "allow_sparse_breakdowns",
    },
    Verb.RANK: {
        "by": "rank_by",
        "operation": "aggregation",
        "order": "ascending",
        "limit": "limit",
        "per_period": "per_period",
        "partition_by": "partition_by",
        "allow_sparse": "allow_sparse_breakdowns",
    },
    Verb.GROWTH: {"operation": "change"},
    Verb.COMPARE: {"by": "on"},
    Verb.SUM_OF: {"by": "on"},
    Verb.SHARE_OF: {"by": "numerator_by"},
    Verb.QUOTIENT_OF: {"by": "numerator_by"},
    Verb.JOIN: {"by": "join_keys"},
    Verb.FILTER: {},
}

# What the last step's `input` and `of` hold of each two-sided verb. `compare` subtracts its
# left side from its right one.
SIDES: Mapping[Verb, tuple[str, str]] = {
    Verb.COMPARE: ("right side", "left side"),
    Verb.SUM_OF: ("left side", "right side"),
    Verb.JOIN: ("left side", "right side"),
    Verb.SHARE_OF: ("numerator", "denominator"),
    Verb.QUOTIENT_OF: ("numerator", "denominator"),
}


@dataclass(frozen=True, kw_only=True)
class CallWords:
    """One call and the derive it compiled to. `sources` holds each frame argument's source,
    by the argument's name."""

    op_spec: OpSpecVariant
    derive: Derive
    sources: Mapping[str, Source]

    def argument(self, pointer: str | None) -> str | None:
        """The argument of the call the derive member at `pointer` is written from."""
        match (pointer or "").removeprefix("/").split("/"):
            case ["derive", "inputs", name, *_]:
                return self._frame(name)
            case ["derive", "steps", index, *rest] if index.isdecimal() and int(index) < len(
                self.derive.steps
            ):
                return self._step_argument(self.derive.steps[int(index)], rest)
        return None

    @property
    def columns_argument(self) -> str | None:
        """The argument that names the columns of the call's rows."""
        verb = self.op_spec.verb
        return "entity_by" if verb is Verb.GROWTH else _ARGUMENTS[verb].get("by")

    def _step_argument(self, step: Mapping[str, Any], rest: Sequence[str]) -> str | None:
        if step["as"] in self.derive.within:
            return self._frame(step["as"])
        member = rest[0] if rest else None
        if member in ("input", "of"):
            return self._frame(step[member])
        if step["op"] == "filter":
            return self._filter_argument(step["where"])
        if member == "period" and hasattr(self.op_spec, "window_start"):
            return "window_end" if rest[1:] == ["to"] else "window_start"
        if member == "match":
            # The compiler writes it from `denominator_by`, or for a call that leaves that out.
            return (
                "denominator_by"
                if getattr(self.op_spec, "denominator_by", None)
                else "denominator_frame_ref"
            )
        return None if member is None else _ARGUMENTS[self.op_spec.verb].get(member)

    def _filter_argument(self, where: Mapping[str, Any]) -> str:
        if self.op_spec.verb is Verb.FILTER:
            return "predicates"
        if "place_level" in where:
            return "place_level"
        for name in _ENTITIES:
            if where["column"] in map(column_word, getattr(self.op_spec, name, {})):
                return name
        return "window_start"

    def _frame(self, name: str) -> str | None:
        """The frame argument the input or step `name` reads."""
        steps = {step["as"]: step for step in self.derive.steps}
        while name in steps and name not in self.derive.within:
            name = steps[name]["input"]
        arguments = {
            source.frame.dataset_id: argument
            for argument, source in reversed(list(self.sources.items()))
        }
        # An input can be one the call names and one a frame written out read.
        datasets = (self.derive.inputs.get(name), self.derive.within.get(name))
        return next((arguments[each] for each in datasets if each in arguments), None)

    @property
    def known_as(self) -> dict[str, str]:
        """What each name dfo-apis can give a frame, a side, a column or an argument of the posted
        definition is in the call."""
        names = {
            name: self._frame(name) or "data behind the frame of the call"
            for name in self.derive.inputs
        }
        names |= {step["as"]: "the frame's rows" for step in self.derive.steps}
        last = self.derive.steps[-1]
        verb = self.op_spec.verb
        if verb in SIDES and last["input"] != last["of"]:
            sides = SIDES[verb]
            names |= {last["input"]: f"the {sides[0]}", last["of"]: f"the {sides[1]}"}
        names[last["as"]] = f"the {verb} itself"
        if (sparse := "allow_sparse") in _ARGUMENTS[verb]:
            names[sparse] = _ARGUMENTS[verb][sparse]
        for source in self.sources.values():
            names |= {
                word: f"the column {name}" for word, name in source.columns.items() if word != name
            }
        return names


def frame_arguments(op_spec: OpSpecVariant) -> dict[str, FrameRef]:
    """Each frame `op_spec` reads, by its argument's name."""
    return {
        name: ref
        for name in ("frame_ref", *_SECOND_FRAMES)
        if isinstance(ref := getattr(op_spec, name, None), FrameRef)
    }


def refusal_of_problem(problem: V2Problem, *, words: CallWords | None) -> ToolRefusal:
    """The refusal of a `/v2` `problem`. With `words` it names the call's argument, and says what
    the names dfo-apis uses are in the call."""
    argument = None if words is None else words.argument(problem.pointer)
    units = _unit_retry(problem, words)
    if units is not None:
        argument = units["parameter"]
    relayed = relayed_problem(problem)
    amounts = _amounts_named(problem)
    fix = {
        **({"parameter": argument} if argument is not None else {}),
        **({"cause": problem.cause} if problem.cause is not None else {}),
        **({"alternatives": list(relayed.alternatives)} if relayed.alternatives else {}),
        **({"amounts": amounts} if amounts else {}),
        **(units or {}),
    }
    if problem.code == ALLOWANCE_EXHAUSTED:
        return ToolRefusal.allowance_exhausted(
            allowance=allowance_named(problem.params), wait_s=problem.retry_after_s
        )
    if problem.action == "fix" and problem.cause in _CODES:
        return _step_refusal(problem, argument=argument, fix=fix, words=words)
    if words is None:
        detail = relayed.detail or relayed.title or relayed.code
    else:
        detail = quoted(problem, known_as=words.known_as)
        if problem.code == "request_invalid":
            return _form_refusal(relayed, detail, argument=argument, fix=fix)
    detail = _at(argument, detail)
    if problem.code in _GONE:
        return _gone_refusal(problem.code, detail, fix=fix)
    if problem.cause == BUILD_OVER_ANONYMOUS_CAP:
        return _over_cap_refusal(detail, fix=fix)
    return _relayed_refusal(relayed, detail, fix=fix)


_PIN_ARGUMENTS: Mapping[Verb, tuple[str, str] | str] = {
    Verb.AGGREGATE: "unit",
    Verb.RANK: "unit",
    Verb.GROWTH: "unit",
    Verb.COMPARE: ("right_unit", "left_unit"),
    Verb.SUM_OF: ("left_unit", "right_unit"),
    Verb.JOIN: ("left_unit", "right_unit"),
    Verb.SHARE_OF: ("numerator_unit", "denominator_unit"),
    Verb.QUOTIENT_OF: ("numerator_unit", "denominator_unit"),
}


def _unit_retry(problem: V2Problem, words: CallWords | None) -> dict[str, Any] | None:  # noqa: PLR0911
    """Only expose a complete candidate set whose failing side belongs to this call."""
    if (
        words is None
        or problem.cause != "unit_heterogeneous"
        or problem.params.get("bounded") is False
    ):
        return None
    step_name, side, values = (problem.params.get(key) for key in ("step", "side", "units"))
    if not isinstance(step_name, str) or side not in ("input", "of"):
        return None
    if (
        step_name in words.derive.within
        or not isinstance(values, list)
        or not 1 <= len(values) <= 10
    ):
        return None
    steps = {step["as"]: step for step in words.derive.steps}
    target = steps.get(step_name)
    if target is None:
        return None
    root = words.derive.steps[-1]
    argument = _PIN_ARGUMENTS.get(words.op_spec.verb)
    if argument is None:
        return None
    if isinstance(argument, tuple):
        if target is root:
            index = 0 if side == "input" else 1
        else:
            if side != "input":
                return None

            def reaches(name: str) -> bool:
                if name == step_name:
                    return True
                node = steps.get(name)
                return node is not None and any(
                    reaches(node[key]) for key in ("input", "of") if key in node
                )

            reached = [reaches(root[key]) for key in ("input", "of")]
            if reached.count(True) != 1:
                return None
            index = reached.index(True)
        parameter = argument[index]
    else:
        parameter = argument
    try:
        if len(json.dumps(values, ensure_ascii=False).encode()) > 4096:
            return None
        parsed = [unit_cell_from_json(value) for value in values]
        if (
            any(value is None for value in parsed)
            or [unit_cell_to_json(value) for value in parsed] != values
        ):
            return None
    except (TypeError, ValueError, UnicodeError):
        return None
    candidates = [
        {"id": raw, "label": f"{unit_name(unit)[:130]} (option {index})", "detail": {}}
        for index, (raw, unit) in enumerate(zip(values, parsed, strict=True), start=1)
        if unit is not None
    ]
    return {"parameter": parameter, "units": values, "disambiguation": {"candidates": candidates}}


def _at(argument: str | None, detail: str) -> str:
    return detail if argument is None else f"{argument}: {detail}"


def _step_refusal(
    problem: V2Problem,
    *,
    argument: str | None,
    fix: Mapping[str, Any],
    words: CallWords | None,
) -> ToolRefusal:
    """A step dfo-apis refuses, under its `cause`, since the runner refuses under the same
    codes."""
    known_as = {} if words is None else words.known_as
    told = calculation_words(problem, names=_NAMES, known_as=known_as)
    detail = _at(argument, told.reason or "")
    code = ToolErrorCode(problem.cause)
    if "units" in fix:
        return ToolRefusal(
            code=code,
            message=f"{detail} Retry with {argument} set to one of the listed units.",
            fix={"detail": detail, **fix},
            runner_retry_mode=RetryMode.CORRECT_AND_RETRY,
        )
    return ToolRefusal(
        code=code,
        message=f"{detail} {_edit(code, told.edit, argument, words=words)}",
        fix={"detail": detail, **fix},
        runner_retry_mode=RetryMode.CORRECT_AND_RETRY,
    )


def _form_refusal(
    relayed: V2Problem, detail: str, *, argument: str | None, fix: dict[str, Any]
) -> ToolRefusal:
    """A body dfo-apis does not take. The compiler wrote it, so dfo-apis has no form for what the
    call asks."""
    form = argument or "this combination of arguments"
    detail = (
        f"No calculation takes {form} as this call states it: {detail} "
        f"Change {argument or 'the arguments named'}"
    )
    return _relayed_refusal(relayed, detail, fix=fix)


def _gone_refusal(code: str, detail: str, *, fix: Mapping[str, Any]) -> ToolRefusal:
    """A version dfo-apis no longer serves, under its own code, which says to a reader why the
    data is gone. The dataset can have another version."""
    return ToolRefusal(
        code=ToolErrorCode(code),
        message=f"{detail.rstrip('.')}. {_READ_AGAIN}.",
        fix={"detail": detail, "tool": "get_data", **fix},
    )


def _over_cap_refusal(detail: str, *, fix: Mapping[str, Any]) -> ToolRefusal:
    """A build over what dfo-apis makes for a caller who is not signed in."""
    return ToolRefusal(
        code=ToolErrorCode.FRAME_TOO_LARGE,
        message=detail,
        fix={"detail": detail, **fix, "kind": BUILD_OVER_ANONYMOUS_CAP},
    )


def _relayed_refusal(relayed: V2Problem, detail: str, *, fix: dict[str, Any]) -> ToolRefusal:
    """Any other problem, as dfo-apis states it."""
    retry = relayed.action == "retry"
    return ToolRefusal.upstream_error(
        upstream_code=relayed.cause or relayed.code,
        detail=detail.rstrip("."),
        retry_after_s=(relayed.retry_after_s or RETRY_AFTER_S) if retry else None,
        service_failure=retry,
        fix=fix,
        action=relayed.action,
    )


def _amounts_named(problem: V2Problem) -> list[str]:
    """The amounts `problem` names (`params.amounts`), in dfo-apis' own words for them, for the
    sentence a reader is told (`fix.amounts`). Empty where it names none."""
    stated = problem.params.get("amounts")
    amounts = stated if isinstance(stated, list) else []
    return [fenced_detail(each) for each in amounts if isinstance(each, str) and each]


_CODES = frozenset(ToolErrorCode)

# The problems of a version dfo-apis no longer serves.
_GONE = frozenset(
    {
        ToolErrorCode.VERSION_EXPIRED,
        ToolErrorCode.VERSION_REPLACED,
        ToolErrorCode.VERSION_WITHDRAWN,
    }
)
_READ_AGAIN = (
    "Call get_data on that frame's dataset, repeat the steps made on the frame, and pass the "
    "frame_ref that gives"
)


# The verbs whose tools take `place_level`.
_LEVELLED = frozenset({Verb.AGGREGATE, Verb.RANK, Verb.SHARE_OF})

# The argument of the tools that each part of an edit is (`common.reading.v2_refusals`).
_NAMES: Mapping[str, str] = {
    "by": "on",
    "share_by": "numerator_by and denominator_by",
    "denominator": "denominator_frame_ref",
    "start": "window_start",
    "end": "window_end",
}


def _edit(
    code: ToolErrorCode, edit: str | None, argument: str | None, *, words: CallWords | None
) -> str:
    """The change that mends a step refused under `code`: `edit`, where the cause has one that is
    the same for every call, else the one this call's verb takes."""
    if edit is not None:
        return edit
    if code is ToolErrorCode.PLACE_LEVELS_MIXED:
        return _one_level_edit(words)
    if code is ToolErrorCode.DERIVED_INPUT_ORDINAL and words is not None:
        return _amounts_edit(words.op_spec.verb)
    if argument is None and words is not None and code is ToolErrorCode.ROLE_AMBIGUOUS:
        # Said of a whole step, whose columns are what tells its rows apart.
        argument = words.columns_argument
    changed = argument if argument is not None else "the call"
    return f"Change {changed}, then call again."


def _one_level_edit(words: CallWords | None) -> str:
    """The change that mends places of several levels."""
    if words is not None and words.op_spec.verb in _LEVELLED:
        return 'Set place_level to the level to keep, such as "Country", then call again.'
    return (
        "Filter the frame with a place_level predicate on that column's type, such as "
        '"Country", then pass that result\'s frame_ref.'
    )


def _amounts_edit(verb: Verb) -> str:
    """The change that mends a `verb` over the positions of a rank of each period."""
    if verb is Verb.GROWTH:
        return 'Set change="absolute": a rank moves by places, not by percentage.'
    if verb is Verb.RANK:
        return (
            "Rank the frame the per-period rank read, with limit set on that one call to keep a "
            "top or bottom N."
        )
    return "Pass the frame the per-period rank read, which holds the amounts."


def refusal_of_failure(failure: Exception, *, words: CallWords | None = None) -> ToolRefusal:
    """The refusal of a call `common.apis.derive` or `common.apis.versions` could not make."""
    match failure:
        case ApisCallError(problem=V2Problem() as problem) | BuildFailed(problem=problem):
            return refusal_of_problem(problem, words=words)
        case ApisCallError():
            wait = failure.retry_after_s or RETRY_AFTER_S
            return ToolRefusal.upstream_error(
                upstream_code=failure.code,
                detail=failure.detail or f"dfo-apis answered {failure.status}",
                retry_after_s=wait if failure.retryable else None,
                service_failure=True,
            )
        case StillBuilding():
            return ToolRefusal.analysis_pending(
                retry_after_s=failure.retry_after_s, operations=[failure.job_id]
            )
        case RowBudgetExhausted():
            return ToolRefusal.upstream_error(
                upstream_code=None,
                detail="this service holds too many rows for other calls just now",
                retry_after_s=ROW_BUDGET_RETRY_AFTER_S,
                service_failure=True,
            )
        case RowsOverCeiling():
            return ToolRefusal.upstream_error(
                upstream_code=None,
                detail=f"{failure.detail}. Filter or aggregate the data further",
                retry_after_s=None,
                service_failure=False,
                action="fix",
            )
        case VersionUnread():
            passing = not isinstance(failure, AnswerUnusable)
            return ToolRefusal.upstream_error(
                upstream_code=None,
                detail=failure.detail,
                retry_after_s=RETRY_AFTER_S if passing else None,
                service_failure=True,
            )
    raise failure


def refusal_of_compile(
    refused: DeriveRefusal,
    *,
    op_spec: OpSpecVariant,
    sources: Mapping[str, Source],
    behind: Mapping[str, str | None],
) -> ToolRefusal:
    """The refusal of a call that has no derived definition, with what gives the role or the
    unit it lacks: the dataset that states the role, else a search that opens it. `behind` is
    what `stated_by` reads of the dataset the refusal names."""
    columns = {**refused.called, **columns_of(sources.values())}
    told = cause_words(refused.cause, names=_NAMES)
    if refused.cause is not None and refused.reason in _MISUSED_VALUES:
        # Under the code of dfo-apis' own refusal, which says to a reader what to do next.
        return ToolRefusal(
            code=ToolErrorCode(refused.cause),
            message=f"{told.reason} {told.edit or _amounts_edit(op_spec.verb)}",
            fix={"detail": told.reason, "reason": str(refused.reason)},
        )
    if refused.reason in _TOO_LONG:
        return ToolRefusal.calculation_too_long(detail=refused.detail, reason=str(refused.reason))
    named = Template(refused.detail or f"{told.reason} {told.edit}")
    detail = named.safe_substitute(
        {word: columns.get(word, word) for word in named.get_identifiers()}
    )
    fix: dict[str, Any] = {"reason": str(refused.reason)}
    # A side the data never had is one no search gives it.
    roles = [role for role in refused.columns if role in behind]
    if refused.not_opened is not None:
        # The search that opens a role makes the edit dfo-apis refused.
        again = f"by {' and '.join(roles)}"
        reason = fenced_detail(refused.not_opened).rstrip(".")
        detail = f"{detail.rstrip('.')}. dfo-apis did not open it: {reason}"
        fix |= {"columns": [columns[role] for role in roles]}
    elif roles:
        fix |= {"columns": [columns[role] for role in roles]}
        # Opening a side the dataset states would replace its members with every one.
        unstated = [role for role in roles if behind[role] is None]
        again = f"with open_roles naming {' and '.join(unstated)}" if unstated else None
        if unstated:
            fix |= {"open_roles": unstated}
        if refused.reason is Reason.COLUMN_UNKNOWN:
            sides = " and ".join(columns[role] for role in roles)
            detail = f"{detail.rstrip('.')}. Its figures add up the data over {sides}"
        if not unstated:
            read = sorted({base for role in roles if (base := behind[role]) is not None})
            fix |= {"spec_ids": read}
            kept = " and ".join(columns[role] for role in roles)
            detail = (
                f"{detail.rstrip('.')}. Call get_data on {' or '.join(read)} and pass that "
                f"frame_ref, or repeat the earlier calculation with {kept} kept as a column."
            )
    elif refused.reason is Reason.UNIT_PIN:
        again = "with unit naming that unit, and leave the unit out of this call"
    else:
        again = None
    if again is not None:
        detail = f"{detail.rstrip('.')}. {search_again(again)}"
    refusal = ToolRefusal.op_spec_invalid(detail=detail.rstrip("."))
    return replace(refusal, fix={**refusal.fix, **fix})


# The uses of values that dfo-apis refuses by what the values are.
_MISUSED_VALUES = frozenset({Reason.POSITIONS, Reason.RATE_DIVIDED, Reason.RATE_SUM})
# The bounds of one derived dataset that a calculation as a whole can pass.
_TOO_LONG = frozenset(
    {Reason.TOO_DEEP, Reason.TOO_MANY_INPUTS, Reason.TOO_MANY_NODES, Reason.TOO_MANY_STEPS}
)
