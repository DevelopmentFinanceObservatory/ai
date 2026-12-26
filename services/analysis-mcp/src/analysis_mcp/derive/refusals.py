"""The refusal of a verb over `/v2` frames, in the words of the call that was made.

dfo-apis refuses a derive by the step and member of the posted definition, whose inputs and
steps the compiler named and whose columns are a definition's words. `CallWords` turns those
back: a pointer into the argument it was written from, and the names in a text into the
call's frames, sides and columns.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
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
from common.mcp.allowance import ALLOWANCE_EXHAUSTED
from common.mcp.refusal import (
    BUILD_OVER_ANONYMOUS_CAP,
    RetryMode,
    fenced_detail,
    relayed_problem,
)
from common.service.row_budget import ROW_BUDGET_RETRY_AFTER_S, RowBudgetExhausted
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from analysis_mcp.derive.compile import Derive, DeriveRefusal, Reason
from analysis_mcp.derive.lines import column_word
from analysis_mcp.derive.sources import Source, columns_of
from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.types import Verb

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

    def text(self, text: str) -> str:
        """`text` with the derive's names and column words as the call states them."""
        names = {name: self._frame(name) or "the frame" for name in self.derive.inputs}
        names |= {step["as"]: "the frame's rows" for step in self.derive.steps}
        last = self.derive.steps[-1]
        sides = SIDES.get(self.op_spec.verb)
        if sides is not None and last["input"] != last["of"]:
            names |= {last["input"]: f"the {sides[0]}", last["of"]: f"the {sides[1]}"}
        names[last["as"]] = str(self.op_spec.verb)
        names["allow_sparse"] = "allow_sparse_breakdowns"
        for source in self.sources.values():
            names |= {word: name for word, name in source.columns.items() if word != name}
        pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))

        def named(found: re.Match[str]) -> str:
            lead, name = found["lead"], names[found["name"]]
            if lead is None or found["name"] == last["as"]:
                return f"{lead or ''}{name}"
            # A step the compiler added is a frame or a side of the call, and no step to name.
            return name[0].upper() + name[1:] if lead[0] == "T" else name

        text = _COLUMN_LIST.sub(
            lambda found: re.sub(r"\bperiod\b", TIME_PERIOD_COLUMN, found[0]), text
        )
        for operation, argument in _OPERATIONS.items():
            text = text.replace(operation, argument)
        return re.sub(rf"(?P<lead>\b[Tt]he step )?(?<!\w)(?P<name>{pattern})(?!\w)", named, text)


# The `operation` dfo-apis tells a caller to send that is another argument here, or another
# tool.
_OPERATIONS: Mapping[str, str] = {
    'send operation "mean"': 'set aggregation to "mean"',
    'send operation "difference"': "call compare",
}

# The columns a text names after the word, where `period` is one and no common noun.
_COLUMN_LIST = re.compile(r"\bcolumns?:? \w+(?:, \w+)*")


def frame_arguments(op_spec: OpSpecVariant) -> dict[str, FrameRef]:
    """Each frame `op_spec` reads, by its argument's name."""
    return {
        name: ref
        for name in ("frame_ref", *_SECOND_FRAMES)
        if isinstance(ref := getattr(op_spec, name, None), FrameRef)
    }


def refusal_of_problem(problem: V2Problem, *, words: CallWords | None) -> ToolRefusal:
    """The refusal of a `/v2` `problem`. A step it refuses takes the reason, its `cause`, as
    the code where this service has it, since the runner refuses under the same codes. With
    `words` it names the call's argument, and its text and columns are the call's."""
    argument = None
    amounts = _amounts_named(problem)
    if words is not None:
        argument = words.argument(problem.pointer)
        problem = replace(problem, detail=problem.detail and words.text(problem.detail))
    # Fenced once its names are the call's own.
    problem = relayed_problem(problem)
    if problem.code == ALLOWANCE_EXHAUSTED:
        return ToolRefusal.allowance_exhausted(builds=True, wait_s=problem.retry_after_s)
    detail = problem.detail or problem.title or problem.code
    if words is not None and problem.code == "request_invalid":
        # The compiler wrote the body, so dfo-apis has no form for what the call asks.
        form = argument or "this combination of arguments"
        detail = f"No calculation takes {form} as this call states it: {detail}"
    elif argument is not None:
        detail = f"{argument}: {detail}"
    fix = {
        **({"parameter": argument} if argument is not None else {}),
        **({"cause": problem.cause} if problem.cause is not None else {}),
        **({"alternatives": list(problem.alternatives)} if problem.alternatives else {}),
        **({"amounts": amounts} if amounts else {}),
    }
    if problem.action == "fix" and problem.cause in _CODES:
        code = ToolErrorCode(problem.cause)
        return ToolRefusal(
            code=code,
            message=f"{detail} {_edit(code, argument, words=words)}",
            fix={"detail": detail, **fix},
            runner_retry_mode=RetryMode.CORRECT_AND_RETRY,
        )
    if problem.code in _GONE:
        # Under its own code, which says to a reader why the data is gone. The dataset can have
        # another version.
        return ToolRefusal(
            code=ToolErrorCode(problem.code),
            message=f"{detail.rstrip('.')}. {_READ_AGAIN}.",
            fix={"detail": detail, "tool": "get_data", **fix},
        )
    if problem.cause == BUILD_OVER_ANONYMOUS_CAP:
        return ToolRefusal(
            code=ToolErrorCode.FRAME_TOO_LARGE,
            message=detail,
            fix={"detail": detail, **fix, "kind": BUILD_OVER_ANONYMOUS_CAP},
        )
    if words is not None and problem.code == "request_invalid":
        detail = f"{detail.rstrip('.')}. Change {argument or 'the arguments named'}"
    retry = problem.action == "retry"
    return ToolRefusal.upstream_error(
        upstream_code=problem.cause or problem.code,
        detail=detail,
        retry_after_s=(problem.retry_after_s or RETRY_AFTER_S) if retry else None,
        service_failure=retry,
        fix=fix,
        action=problem.action,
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

# Each way past a figure that counts amounts twice answers another question.
_ASK_WHICH = "When the question does not say which it wants, ask the user."

# The change that mends a step refused under each code, where it is the same for every call.
_EDITS: Mapping[ToolErrorCode, str] = {
    ToolErrorCode.COVERAGE_INSUFFICIENT: (
        "Filter the frame to the members or years that have data, then pass that result's "
        "frame_ref."
    ),
    ToolErrorCode.PERIOD_ENDS_BEFORE_IT_STARTS: (
        "Change window_start or window_end, then call again."
    ),
    ToolErrorCode.SERIES_COUNTED_TWICE: (
        "Give the series that includes the others alone, or the ones inside it without it. "
        f"{_ASK_WHICH}"
    ),
    ToolErrorCode.STOCK_ADDED_OVER_YEARS: (
        f"Read one year, or call growth for the change between two. {_ASK_WHICH}"
    ),
    ToolErrorCode.SHARE_PART_OUTSIDE: (
        "Pass as denominator_frame_ref data that includes the numerator, for the same places "
        "and years, then call again."
    ),
}


def _edit(code: ToolErrorCode, argument: str | None, *, words: CallWords | None) -> str:
    """The change that mends a step refused under `code`. A derive has no step that picks a
    unit, so the data is read again in one."""
    if code is ToolErrorCode.PLACE_LEVELS_MIXED:
        return _one_level_edit(words)
    if code in _EDITS:
        return _EDITS[code]
    if code is ToolErrorCode.DERIVED_INPUT_ORDINAL and words is not None:
        return _amounts_edit(words.op_spec.verb)
    if code is ToolErrorCode.UNIT_HETEROGENEOUS:
        return _searched("with one unit")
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
    refused: DeriveRefusal, *, op_spec: OpSpecVariant, sources: Mapping[str, Source]
) -> ToolRefusal:
    """The refusal of a call that has no derived definition, with what gives the role or the
    unit it lacks: the dataset that states the role, else a search that opens it."""
    columns = columns_of(sources.values())
    if refused.reason is Reason.POSITIONS:
        detail = (
            "The frame holds rank positions, or differences of them, and no measured values. "
            "They can be subtracted, and not ranked, divided or read as a relative change."
        )
        return ToolRefusal(
            code=ToolErrorCode.DERIVED_INPUT_ORDINAL,
            message=f"{detail} {_amounts_edit(op_spec.verb)}",
            fix={"detail": detail, "reason": str(refused.reason)},
        )
    if refused.reason in _TOO_LONG:
        return ToolRefusal.calculation_too_long(detail=refused.detail, reason=str(refused.reason))
    detail = refused.detail
    for word, name in columns.items():
        detail = re.sub(rf"\b{re.escape(word)}\b", name, detail)
    fix: dict[str, Any] = {"reason": str(refused.reason)}
    behind = next((s for s in sources.values() if s.frame.dataset_id == refused.dataset_id), None)
    # A side the data never had is one no search gives it.
    roles = [role for role in refused.columns if behind is not None and role in behind.columns]
    if refused.not_opened is not None:
        # The search that opens a role makes the edit dfo-apis refused.
        again = f"by {' and '.join(roles)}"
        reason = fenced_detail(refused.not_opened).rstrip(".")
        detail = f"{detail.rstrip('.')}. dfo-apis did not open it: {reason}"
        fix |= {"columns": [columns[role] for role in roles]}
    elif roles:
        fix |= {"columns": [columns[role] for role in roles]}
        # Opening a side the dataset states would replace its members with every one.
        unstated = [role for role in roles if behind is not None and role not in behind.named]
        again = f"with open_roles naming {' and '.join(unstated)}" if unstated else None
        if unstated:
            fix |= {"open_roles": unstated}
        if refused.reason is Reason.COLUMN_UNKNOWN:
            sides = " and ".join(columns[role] for role in roles)
            detail = f"{detail.rstrip('.')}. Its figures add up the data over {sides}"
        if not unstated and behind is not None:
            read = sorted({behind.named[role] for role in roles})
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
        detail = f"{detail.rstrip('.')}. {_searched(again)}"
    refusal = ToolRefusal.op_spec_invalid(detail=detail.rstrip("."))
    return replace(refusal, fix={**refusal.fix, **fix})


# The bounds of one derived dataset that a calculation as a whole can pass.
_TOO_LONG = frozenset(
    {Reason.TOO_DEEP, Reason.TOO_MANY_INPUTS, Reason.TOO_MANY_NODES, Reason.TOO_MANY_STEPS}
)


def _searched(again: str) -> str:
    return (
        f"Search for the data again {again}, call get_data on the dataset it finds, and pass "
        "that frame_ref."
    )
