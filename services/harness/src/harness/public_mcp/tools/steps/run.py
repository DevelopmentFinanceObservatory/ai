"""`run_steps`: check a whole plan of ops, then run it in dependency order.

A plan is a list of at most `MAX_STEPS` steps, each `{id, op, args}`, an optional
`return`, the ids of the steps whose whole digest the answer carries (the last step by
default), and an optional `goal`, what the user wants to find out, which orders the
`Next:` line of each returned frame and reaches no op. A `goal` that is no string is
advice no line can read, so it is dropped. A `goal` inside a step's `args`,
or beside its `op`, is advice no op reads, so it is dropped before the step is checked:
every op's schema leaves it out.

A step reads a frame through a frame argument (`FRAME_ARGUMENTS`): either an earlier
step's id or the `{spec_id, content_version}` pair a result returned; a `chart` step's
`show` may instead list the values to draw. A frame argument may also sit beside `op`
as the step's `frame_ref`, which moves into `args` when `args` names none.

`validate_plan` checks every step before any runs and reports every problem at once,
each naming its step, field and code: ids, ops, references and frames, and each step's
`args` against its op's schema in the catalogue (`harness.public_mcp.catalogue.Catalogue.op_schema`). A plan
never fetches: `get_data` is no op, and a frame passed without its `content_version` is
refused, since a bare `spec_` id would fetch inside the plan and a bare `ops_` id names
no frame on its own. A list of more than `MAX_STEPS` steps is refused before any step is
read. A content version is a hash only a result returns, so a pair that
carries one names a frame `get_data` or an op already produced.

Validation makes no shape decision: whether an op runs on a frame is the engine's call,
and an op's own refusal comes back on its step's line and in the envelope. A plan with any problem
refuses whole, `steps_invalid` (`steps_invalid`), and runs nothing.

`run_plan` runs the steps as their references allow, at most `CONCURRENCY` at once,
under the call's deadline (`common.service.call_limit.current_call_deadline`), which each op
reads to bound its own work. Each step ends in one `StepState`: `ok`, `refused`,
`skipped` when a step it reads did not end `ok`, or `not_run` when the deadline passed
before it started or while it ran. Independent steps keep running when one refuses,
and the steps that finished return whatever the deadline cut. Nothing is retried. The
call owns every step: a call cancelled while steps wait or run cancels them all, so no
step starts after the call has ended.

`render_plan` writes the answer: one line per step, the whole digest of each returned
step that ran, followed by the `Next:` line of the frame it returned when the plan runs
with a `StepLine` (one line, and one Jev exchange, per returned frame, the facts reads
behind them shared and bounded by `plan_reads`), and, when a step did not end `ok`, the
envelope of the steps that did not as the last line, each with its refusal's code, retry
mode and `fix`, which names the op (`fix.op`) and lists its arguments (`fix.accepted`).
A step that ran and is not returned names its warning codes on its line, with the
caveats its digest lists or, for a chart, the caveats its card states. A plan with a
step that did not end `ok` is an error. Each step's entry says how it ended and what
its own refusal advises (code, retry mode, message, `fix`). The executor notes each
write as it goes to the child (`harness.public_mcp.ops.note_write`): a create, or a
patch of the component it names. A step whose write's outcome nobody saw, cut by the
deadline or refused with a code other than those answered before a write is stored
(`_PRE_WRITE_CODES`), says so: a create `may_have_written`, since a create is
idempotent only within one presentation-mcp `create_component` call, which mints the
`cmw_` write token dfo-apis `assembler.pipeline.write.write_component` keys its replay
on, so its chart may already exist and sending the step again can write a second one;
a patch `may_have_patched` its component, and sending it again is safe. `completed`
maps each finished step to its handle: a chart's `{component_id, write_token}`, another
step's frame, null for a step that returned neither. Each non-ok step's entry carries its
code, retry mode and `fix`: a refusal's; a skipped step's, to resend it with the steps it
reads; a cut step's, to narrow its frame or send it again later. The top level is derived from `fix.resend` alone,
the steps a retry sends again (`_resend_ids`), each one whose own entry gives the action:
refused with a retry mode of its own that allows a retry, skipped, or cut, whose reads
are resent too or finished with a frame. Left out, for the caller's judgement, are a
step whose write may have landed, since a resent patch can undo a later edit and a
resent create can write a second chart; a `do_not_retry` step; a `refresh_then_retry`
step reading a finished step, whose frame a retry would pass unrefreshed; and the steps
reading any of them. The retry mode is `do_not_retry` when no step is resent, the
resent steps' when they share one, else `correct_and_retry`, with the largest
`retry_after_s` of the resent steps; `fix` is `resend`, with `"steps": "fewer"` when the
deadline cut a step and more than one is resent; the code and upstream code are the
first resent refused step's, else the first refused step's, else `steps_not_run`
(`_coded`); the message names the steps left out. An entry left out of `fix.resend` is
`do_not_retry`, saying why: a create that may have landed may have made its chart; a
patch that may have landed needs its component read before any further edit. A
refused step's own diagnosis stays in its entry as `upstream` (`_held_back`). A step
reading a chart step as a frame is refused with the plan (`validate_plan`), since a
chart returns no frame. The digests of the returned steps that ran stay in the content.
`_meta["dfo/steps"]` lists every step as `{id, op, state, code, expansion}` for hosts
and the eval, `expansion` naming the analysis verbs the step ran.

A plan holds `min(CONCURRENCY, steps)` in-flight slots and draws one token per step
(`RUN_STEPS_COST`), admitted whole before it runs. Its ops run in process through an
`harness.public_mcp.ops.OpExecutor`, so none is charged again.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, override

from analysis_mcp.digest.shared import LEAD_CHARS, result_warnings
from common.apis.move_facts import MoveFacts
from common.materialisation.records.record_verdict import RecordVerdict
from common.mcp.refusal import (
    RetryMode,
    internal_error_message,
    log_unexpected_error,
    refusal_meta,
)
from common.mcp.refusal_result import refusal_result
from common.service.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
    use_call_deadline,
)
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaError
from mcp import types as mt
from mcp.types import TextContent, ToolAnnotations
from pydantic import PrivateAttr

from harness.public_mcp.catalogue import (
    CHART,
    VERBS,
    Catalogue,
    discriminator,
    frame_pair,
    trim,
)
from harness.public_mcp.ops.ops import (
    OpExecutor,
    OpHandler,
    OpResult,
    WriteKind,
    public_refusal,
    recording_writes,
    refused_op,
)
from harness.public_mcp.ops.refusals import stamped
from harness.public_mcp.server.admission import AdmissionCost, ToolCost

logger = logging.getLogger(__name__)

RUN_STEPS = "run_steps"
MAX_STEPS = 12
# How many steps run at once, which is also the most in-flight slots a plan holds.
CONCURRENCY = 2
# The codes `write_component` answers only before a write is stored, so a refusal with
# one of them wrote nothing. They are the rows of `refusals._PRESENTATION_MESSAGES`,
# every code presentation-mcp's tools answer, less those a lost reply or a failing
# service answers (`service_unavailable`, `transient_unavailable`, `timeout`,
# `upstream_error`, `internal_error`) and `not_found`, a read's. Each is a check of the
# executor (`request_invalid`, `capability_unavailable`), presentation-mcp's own check
# before it calls the platform (`frame_ref_incomplete`, `rendering_not_recorded`,
# `schema_invalid`, `method_not_allowed`), or a refusal the dfo-apis components door
# answers from `assembler.pipeline.write.write_component` or its allowance before the
# write's transaction commits, which stores nothing: a create that stored its card
# answers 201 whatever follows (`presentation_api.doors.components`).
_PRE_WRITE_CODES = frozenset(
    {
        "request_invalid",
        "capability_unavailable",
        "frame_ref_incomplete",
        "rendering_not_recorded",
        "schema_invalid",
        "method_not_allowed",
        "frame_unavailable",
        "allowance_exhausted",
        "binding_invalid",
        "constraint_violation",
        "resource_exhausted",
        "release_mismatch",
        "unsupported_schema_version",
        "write_refused",
        "edit_conflict",
    }
)
# The deadline of a plan run with none set, as the public parent sets one: the call
# limit less the margin a refusal needs to reach the caller.
DEFAULT_DEADLINE_S = EXTERNAL_CALL_LIMIT_S - EXTERNAL_CALL_MARGIN_S
# The `_meta` key listing every step's account.
STEPS_META_KEY = "dfo/steps"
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
_PROBLEM_CHARS = 300
# How many failing ops' schemas a `steps_invalid` refusal shows.
_SCHEMAS_SHOWN = 2
# How many of a step's caveats its line shows, each capped as its digest caps it.
_CAVEATS_SHOWN = 3

type StepState = Literal["ok", "refused", "skipped", "not_run"]
_STATES: tuple[StepState, ...] = ("ok", "refused", "skipped", "not_run")

# The move facts over the frame a pair names, `None` when unknown, or the verdict of a
# `spec_` frame's record read that refuses before any facts are read. The macros and
# `chart` both read them through `harness.public_mcp.ops.macros.stated_facts`.
type FactsOf = Callable[[Mapping[str, str]], Awaitable[MoveFacts | RecordVerdict | None]]

# The move facts each step of the plan running now stated over the frame it produced,
# by that frame's pair (`step_facts`), `None` outside a plan.
_STEP_FACTS: ContextVar[dict[tuple[str, str], MoveFacts | None] | None] = ContextVar(
    "run_steps_step_facts", default=None
)


@dataclass(frozen=True, slots=True)
class HeldFacts:
    """The move facts the step that produced a frame stated over it, `None` when it
    stated none."""

    facts: MoveFacts | None


def step_facts(frame: Mapping[str, str]) -> HeldFacts | None:
    """The move facts an earlier step of the plan running now stated over the frame
    `frame` names (`OpResult.facts`), `None` outside a plan or for a frame no step of it
    produced. A step's op reads them in place of asking dfo-apis, a step that stated
    none included."""
    held = _STEP_FACTS.get()
    pair = (frame.get("spec_id", ""), frame.get("content_version", ""))
    if held is None or pair not in held:
        return None
    return HeldFacts(held[pair])


@dataclass
class _LineReads:
    """The move-facts reads the `Next:` lines of one plan's returned frames share: one
    per frame, at most `CONCURRENCY` at once, as the plan's admission allows."""

    gate: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(CONCURRENCY))
    reads: dict[tuple[str, str], asyncio.Task[MoveFacts | RecordVerdict | None]] = field(
        default_factory=dict
    )


# The reads of the plan whose `Next:` lines are being rendered (`next_lines`).
_LINE_READS: ContextVar[_LineReads | None] = ContextVar("run_steps_line_reads", default=None)


def plan_reads(facts_of: FactsOf) -> FactsOf:
    """`facts_of`, read once per frame and at most `CONCURRENCY` at once while
    `next_lines` renders one plan's lines, and as it is otherwise. A line that stops
    waiting leaves the read to the others that wait on it."""

    async def read(frame: Mapping[str, str]) -> MoveFacts | RecordVerdict | None:
        shared = _LINE_READS.get()
        if shared is None:
            return await facts_of(frame)
        pair = (frame.get("spec_id", ""), frame.get("content_version", ""))
        if pair not in shared.reads:

            async def bounded() -> MoveFacts | RecordVerdict | None:
                async with shared.gate:
                    return await facts_of(frame)

            shared.reads[pair] = asyncio.ensure_future(bounded())
        return await asyncio.shield(shared.reads[pair])

    return read


type CatalogueSource = Callable[[], Awaitable[Catalogue]]

# The `Next:` line of one returned step's frame: its result's `_meta`, the plan's
# `goal` as sent and its digest, to the line or `None`
# (`harness.public_mcp.ops.next_projection.step_line`).
type StepLine = Callable[[Mapping[str, Any] | None, object, str], Coroutine[Any, Any, str | None]]


def plan_cost(arguments: Mapping[str, Any]) -> AdmissionCost:
    """A plan's admission cost: `min(CONCURRENCY, steps)` slots and one token per step,
    counting a plan that is no list of steps as one and one longer than `MAX_STEPS` as
    `MAX_STEPS`, since validation refuses both."""
    steps = arguments.get("steps")
    count = min(max(len(steps), 1), MAX_STEPS) if isinstance(steps, list) else 1
    return AdmissionCost(slots=min(CONCURRENCY, count), tokens=count)


RUN_STEPS_COST = ToolCost(most=AdmissionCost(slots=CONCURRENCY, tokens=MAX_STEPS), of=plan_cost)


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


def _goal(arguments: Mapping[str, Any]) -> str | None:
    """The plan's `goal`, `None` when it sends none or sends one that is no string,
    which is advice and is dropped."""
    goal = arguments.get(GOAL)
    return goal if isinstance(goal, str) else None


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
        problems.append(_problem(path.removeprefix("."), message[:_PROBLEM_CHARS]))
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


def argument_problems(schema: Mapping[str, Any], args: Any) -> list[dict[str, str]]:
    """`schema_problems` of a tool's own arguments, each as `{field, say}`. A tool's
    refusal is one `request_invalid` and names no step, so neither is repeated."""
    return [
        {"field": found["field"], "say": found["say"]}
        for found in schema_problems(schema, args, prefix="")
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
        code="steps_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"The plan was not run: {len(problems)} problem(s).\n{lines}",
        fix=stamped({"fix": fix}, kind="tool", name=RUN_STEPS, accepted=_PLAN_KEYS)["fix"],
    )


# ----------------------------------------------------------------------------
# Execution


@dataclass
class StepResult:
    """How one step ended: its state, the op's result once it ran, and why a step that
    did not run did not."""

    id: str
    op: str
    state: StepState = "not_run"
    result: OpResult | None = None
    reason: str = ""
    started: bool = False
    # The write the step's op sent (`harness.public_mcp.ops.ops.note_write`), noted as it
    # is sent, and the component a patch names.
    write: WriteKind | None = None
    write_component: str | None = None

    @property
    def write_unknown(self) -> bool:
        """Whether the step sent a write whose outcome nobody saw: the deadline cut the
        step, or it refused with a code other than one answered before a write is stored
        (`_PRE_WRITE_CODES`)."""
        if self.write is None:
            return False
        code = None if self.result is None else self.result.code
        return self.state == "not_run" or (self.state == "refused" and code not in _PRE_WRITE_CODES)

    @property
    def may_have_written(self) -> bool:
        """Whether a create the step sent may have landed, so its chart may already
        exist and sending the step again can write a second one. A create is idempotent
        only within one presentation-mcp `create_component` call, which mints the `cmw_`
        token dfo-apis `assembler.pipeline.write.write_component` keys its replay on."""
        return self.write == "create" and self.write_unknown

    @property
    def may_have_patched(self) -> str | None:
        """The component a patch the step sent may have landed on, `None` when it sent
        none or its outcome is known. Sending the patch again is safe."""
        return self.write_component if self.write == "patch" and self.write_unknown else None

    def note(self, kind: WriteKind, component_id: str | None) -> None:
        """Record the write the step's op is sending (`recording_writes`)."""
        self.write, self.write_component = kind, component_id

    def account(self) -> dict[str, Any]:
        """The step as `_meta["dfo/steps"]` lists it: its `expansion` names the
        analysis verbs it ran, and leaves out the reads and writes, which are no ops."""
        result = self.result
        return {
            "id": self.id,
            "op": self.op,
            "state": self.state,
            "code": None if result is None else result.code,
            "expansion": [] if result is None else [t for t in result.expansion if t in VERBS],
        }


async def run_plan(
    plan: Plan,
    *,
    handlers: Mapping[str, OpHandler],
    executor: OpExecutor,
    deadline: CallDeadline,
    concurrency: int = CONCURRENCY,
) -> list[StepResult]:
    """Run `plan`'s steps, each once every step it reads has ended, at most
    `concurrency` at once, until `deadline`. A step still waiting at the deadline, or
    still running then, ends `not_run`. A cancelled run cancels every step and waits
    for them before the cancellation goes on. The move facts a step's result states over its
    frame, `None` when it states none, are held for the later steps' ops
    (`step_facts`)."""
    results = {s["id"]: StepResult(id=s["id"], op=s["op"]) for s in plan.steps}
    held: dict[tuple[str, str], MoveFacts | None] = {}
    ended = {s["id"]: asyncio.Event() for s in plan.steps}
    gate = asyncio.Semaphore(concurrency)

    async def run_step(index: int) -> None:
        step = plan.steps[index]
        result = results[step["id"]]
        try:
            for dep in sorted(plan.deps[index]):
                await ended[dep].wait()
            blocked = [d for d in sorted(plan.deps[index]) if results[d].state != "ok"]
            if blocked:
                result.state = "skipped"
                result.reason = "reads " + ", ".join(f"{d} ({results[d].state})" for d in blocked)
                return
            async with gate:
                if deadline.remaining() <= 0:
                    result.reason = "the call's deadline passed before it started"
                    return
                result.started = True
                arguments = _resolved(step, plan.frames[index], results)
                if isinstance(arguments, OpResult):
                    outcome = arguments
                else:
                    with recording_writes(result.note):
                        outcome = await handlers[step["op"]](arguments, executor)
            result.result = outcome
            result.state = "ok" if outcome.ok else "refused"
            if outcome.ok and outcome.frame_ref is not None:
                frame = outcome.frame_ref
                held[(frame["spec_id"], frame["content_version"])] = outcome.facts
        except Exception:
            log_unexpected_error(logger, f"run_steps: step {result.id}")
            result.result = refused_op(
                result.op,
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message=internal_error_message(subject=result.op),
                fix={"step": result.id},
            )
            result.state = "refused"
        finally:
            ended[step["id"]].set()

    # Each step's task copies the context it is created in, so every step reads `held`.
    token = _STEP_FACTS.set(held)
    try:
        pending = {asyncio.create_task(run_step(i)) for i in range(len(plan.steps))}
    finally:
        _STEP_FACTS.reset(token)
    try:
        while pending and (remaining := deadline.remaining()) > 0:
            _, pending = await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
    finally:
        # The request owns every step: at the deadline, or when the request itself is
        # cancelled, no step outlives it, so none starts after its admission ends.
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    cut = [r for r in results.values() if r.state == "not_run"]
    for result in cut:
        if not result.reason:
            result.reason = (
                "the call's deadline passed before it finished"
                if result.started
                else "the call's deadline passed before it started"
            )
    for result in results.values():
        if result.write_unknown:
            said = (
                "its chart may already exist, and sending the step again can write a second one"
                if result.may_have_written
                else f"the patch may have landed on {result.write_component}: read the "
                "component before any further edit"
            )
            result.reason = f"{result.reason}; {said}" if result.reason else said
    if cut:
        # A plan none of whose steps refused answers `steps_not_run`, whose span the
        # parent records as an `ERROR`, so this line naming the steps is a warning.
        # Beside a refusal the plan answers the refusal's code, and this line is the
        # error.
        refused = any(r.state == "refused" for r in results.values())
        logger.log(
            logging.ERROR if refused else logging.WARNING,
            "run_steps: the call's deadline cut %d of %d step(s): %s",
            len(cut),
            len(results),
            ", ".join(r.id for r in cut),
        )
    return [results[s["id"]] for s in plan.steps]


def _resolved(
    step: Mapping[str, Any], frames: Mapping[str, FrameArgument], results: Mapping[str, StepResult]
) -> dict[str, Any] | OpResult:
    """`step`'s arguments with each frame argument as a pair, or the refusal of a step
    that reads one which produced no frame."""
    arguments = dict(step["args"])
    for key, frame in frames.items():
        if not isinstance(frame, StepRef):
            arguments[key] = dict(frame)
            continue
        read = results[frame.step].result
        if read is None or read.frame_ref is None:
            return refused_op(
                step["op"],
                code="step_has_no_frame",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"{frame.step} returned no frame for {key} to read.",
                fix={"step": frame.step},
            )
        arguments[key] = dict(read.frame_ref)
    return arguments


# ----------------------------------------------------------------------------
# The answer


def render_plan(
    plan: Plan,
    results: Sequence[StepResult],
    *,
    catalogue: Catalogue,
    next_of: Mapping[str, str] | None = None,
) -> ToolResult:
    """The answer to a plan that ran: a line per step, the whole digest of each
    returned step that ran, each followed by its `Next:` line in `next_of`, by step id,
    and, when a step did not end `ok`, an error whose envelope, also the last line,
    carries a top level derived from the steps to resend alone (`_resend_ids`,
    `_coded`, `_resend_guidance`), each finished step's handle as `completed`
    (`_handle`), and an entry for each other step with its own refusal. A step's
    refusal is its op's own (`_public_refusal`)."""
    next_of = next_of or {}
    refusals = {result.id: _public_refusal(result, catalogue) for result in results}
    counts = {state: sum(r.state == state for r in results) for state in _STATES}
    head = "run_steps: " + ", ".join(f"{n} {state}" for state, n in counts.items() if n) + "."
    lines = [
        head,
        *(
            _step_line(result, refusals[result.id], returned=result.id in plan.returns)
            for result in results
        ),
    ]
    blocks = ["\n".join(lines)]
    blocks.extend(
        f"[{step}] {outcome.op}:\n{outcome.text}"
        + (f"\n\n{next_of[step]}" if step in next_of else "")
        for step, outcome in _returned(plan, results)
    )
    meta: dict[str, Any] = {STEPS_META_KEY: [r.account() for r in results]}
    if all(r.state == "ok" for r in results):
        return ToolResult(content=[TextContent(type="text", text="\n\n".join(blocks))], meta=meta)
    resend = _resend_ids(plan, results, refusals)
    coded = _coded(results, resend)
    code = _code_of(coded) if coded is not None else "steps_not_run"
    completed = {r.id: _handle(r.result) for r in results if r.state == "ok"}
    entries = {
        r.id: _held_back(
            _summary(r, refusals[r.id], reads=sorted(plan.deps[index])),
            result=r,
            resend=resend,
            reads_finished=any(results[i].state == "ok" for i in _indexes(plan, index)),
        )
        for index, r in enumerate(results)
        if r.state != "ok"
    }
    guidance = _resend_guidance(results, resend, entries, completed=bool(completed))
    envelope = {
        "code": code,
        **guidance,
        **({"completed": completed} if completed else {}),
        "steps": list(entries.values()),
    }
    blocks.append(json.dumps(envelope, separators=(",", ":"), ensure_ascii=False))
    upstream = _upstream_code_of(coded) if coded is not None else None
    meta.update(refusal_meta(code=code, upstream_code=upstream))
    return ToolResult(
        content=[TextContent(type="text", text="\n\n".join(blocks))],
        structured_content=envelope,
        meta=meta,
        is_error=True,
    )


def _coded(results: Sequence[StepResult], resend: Collection[str]) -> StepResult | None:
    """The step whose refusal code, and upstream code, the plan answers with: the first
    refused step, in plan order, among those resent, else the first refused step; `None`
    when no step refused, whose code is the deadline's, `steps_not_run`."""
    refused = [r for r in results if r.state == "refused"]
    return next((r for r in refused if r.id in resend), refused[0] if refused else None)


def _resend_guidance(
    results: Sequence[StepResult],
    resend: Sequence[str],
    entries: Mapping[str, Mapping[str, Any]],
    *,
    completed: bool,
) -> dict[str, Any]:
    """The top level of a failed plan, derived from the steps to send again, `resend`,
    alone: `do_not_retry` when none can be, the resent steps' retry mode when they share
    one, else `correct_and_retry`, with the largest `retry_after_s` of their entries
    when one has a delay; `fix` names `resend`, and `"steps": "fewer"` when the deadline
    cut a step and more than one is resent, so they go over more than one call. Each
    step's own code, retry mode, wait and `fix` stay in its entry (`_summary`)."""
    left = [r.id for r in results if r.state != "ok" and r.id not in resend]
    fewer = len(resend) > 1 and any(r.state == "not_run" for r in results)
    if resend:
        message = (
            f"run_steps: resend {', '.join(resend)}, each as its entry in steps says"
            + (
                ", with the handles in completed in place of the ids of finished steps not resent"
                if completed
                else ""
            )
            + ("; the deadline passed, so send fewer steps per call." if fewer else ".")
        )
    else:
        message = "run_steps: no step is resent."
    if left:
        message += (
            f" {', '.join(left)} {'is' if len(left) == 1 else 'are'} not resent and need "
            "your judgement; each entry in steps says why."
        )
    modes = {entries[step].get("retry_mode") for step in resend if step in entries}
    if not resend:
        mode = RetryMode.DO_NOT_RETRY.value
    elif len(modes) == 1 and None not in modes:
        [mode] = modes
    else:
        mode = RetryMode.CORRECT_AND_RETRY.value
    guidance: dict[str, Any] = {
        "retry_mode": mode,
        "message": message,
        "fix": {"resend": list(resend), **({"steps": "fewer"} if fewer else {})},
    }
    delays = [
        delay
        for step in resend
        if (delay := entries.get(step, {}).get("retry_after_s")) is not None
    ]
    if delays:
        guidance["retry_after_s"] = max(delays)
    return guidance


def _resend_ids(
    plan: Plan, results: Sequence[StepResult], refusals: Mapping[str, Mapping[str, Any] | None]
) -> list[str]:
    """The steps a retry sends again, in plan order: each `_resendable` step every step
    of which it reads is resent too, or finished with a frame, which the retry passes in
    place of its id. A step reading a step left out, or a finished chart, whose handle is
    a component and no frame, is left out, since its read would fail. So is a
    `refresh_then_retry` step reading a finished step, whose frame a retry would pass
    unrefreshed; its entry keeps its own guidance."""
    by_id = {r.id: r for r in results}
    resend: set[str] = set()
    for index, result in enumerate(results):
        reads_held = all(
            dep in resend
            or (
                by_id[dep].state == "ok"
                and (outcome := by_id[dep].result) is not None
                and outcome.component is None
                and outcome.frame_ref is not None
            )
            for dep in plan.deps[index]
        )
        refreshes = (refusals.get(result.id) or {}).get(
            "retry_mode"
        ) == RetryMode.REFRESH_THEN_RETRY.value and any(
            by_id[dep].state == "ok" for dep in plan.deps[index]
        )
        if reads_held and not refreshes and _resendable(result, refusals.get(result.id)):
            resend.add(result.id)
    return [r.id for r in results if r.id in resend]


def _resendable(result: StepResult, refusal: Mapping[str, Any] | None) -> bool:
    """Whether `result`'s step may be sent again: refused with a retry mode of its own
    that allows a retry, skipped, or cut, and in no case one whose write may have landed
    (`StepResult.write_unknown`), since a resent patch can undo a later edit and a
    resent create can write a second chart."""
    if result.write_unknown:
        return False
    if result.state == "refused":
        mode = (refusal or {}).get("retry_mode")
        return mode not in (None, RetryMode.DO_NOT_RETRY.value)
    return result.state in ("skipped", "not_run")


def _handle(outcome: OpResult | None) -> Mapping[str, str] | None:
    """A finished step's handle: the component a chart wrote, else the frame it
    returned, `None` when it returned neither."""
    if outcome is None:
        return None
    return outcome.component or outcome.frame_ref


def _returned(plan: Plan, results: Sequence[StepResult]) -> list[tuple[str, OpResult]]:
    """The steps whose whole digest the answer carries, returned and ended `ok`, each
    as its id and result."""
    return [
        (result.id, result.result)
        for result in results
        if result.id in plan.returns and result.state == "ok" and result.result is not None
    ]


async def next_lines(
    plan: Plan, results: Sequence[StepResult], *, line: StepLine, goal: object
) -> dict[str, str]:
    """The `Next:` line of each returned step's frame, by step id, all rendered at
    once, so Jev runs once per returned frame and the lines wait for it together. The
    facts reads the lines make through `plan_reads` are shared and bounded for the
    plan, and none outlives this call."""
    shared = _LineReads()
    token = _LINE_READS.set(shared)
    try:
        async with asyncio.TaskGroup() as group:
            tasks = {
                step: group.create_task(line(outcome.meta, goal, outcome.text))
                for step, outcome in _returned(plan, results)
            }
    finally:
        _LINE_READS.reset(token)
        for read in shared.reads.values():
            read.cancel()
        await asyncio.gather(*shared.reads.values(), return_exceptions=True)
    return {step: rendered for step, task in tasks.items() if (rendered := task.result())}


def _public_refusal(result: StepResult, catalogue: Catalogue) -> dict[str, Any] | None:
    """The refusal a step that refused answers: its op's own, a child's converted
    (`harness.public_mcp.ops.public_refusal`), naming the op and its arguments
    (`harness.public_mcp.refusals.stamped`); `None` for a step that did not refuse."""
    outcome = result.result
    if outcome is None or outcome.ok:
        return None
    converted = public_refusal(outcome, name=result.op)
    accepted = (
        list(catalogue.op_schema(result.op)["properties"]) if result.op in catalogue.schemas else []
    )
    return stamped(converted.refusal or {}, kind="op", name=result.op, accepted=accepted)


def _step_line(result: StepResult, refusal: Mapping[str, Any] | None, *, returned: bool) -> str:
    """One step's line: how it ended, and for a step that ran its lead (`_lead`), with
    the caveats its digest lists and those its warnings state in words when the answer
    does not carry that digest."""
    outcome = result.result
    if result.state == "ok" and outcome is not None:
        line = f"- {result.id} {result.op} ok: {_lead(outcome)}"
        caveats = [
            *result_warnings(outcome.text),
            *(f"{w.code}: {w.detail}" for w in outcome.warnings if w.detail),
        ]
        if not returned and caveats:
            shown = " | ".join(caveats[:_CAVEATS_SHOWN])
            more = len(caveats) - _CAVEATS_SHOWN
            line += f" · caveats: {shown}" + (f" (+{more} more)" if more > 0 else "")
        return line
    if result.state == "refused" and outcome is not None:
        message = str((refusal or {}).get("message") or "")[:_PROBLEM_CHARS]
        return f"- {result.id} {result.op} refused ({outcome.code}): {message}"
    return f"- {result.id} {result.op} {result.state}: {result.reason}"


def _lead(outcome: OpResult) -> str:
    """A finished step's line: its digest's first line, its frame, and the codes of its
    warnings (`harness.public_mcp.ops.OpResult.warnings`)."""
    text = outcome.text
    parts = [text.strip().split("\n", 1)[0][:LEAD_CHARS]]
    if outcome.frame_ref is not None:
        frame = outcome.frame_ref
        parts.append(f"spec_id={frame['spec_id']}, content_version={frame['content_version']}")
    codes = list(dict.fromkeys(warning.code for warning in outcome.warnings))
    if codes:
        parts.append(f"warnings: {', '.join(codes)}")
    return " · ".join(part for part in parts if part)


def _code_of(result: StepResult) -> str:
    return (result.result.code if result.result is not None else None) or "internal_error"


def _upstream_code_of(result: StepResult) -> str | None:
    """The upstream service's own code the step's refusal names, if any."""
    outcome = result.result
    if outcome is None:
        return None
    if outcome.upstream_code is not None:
        return outcome.upstream_code
    return outcome.child.upstream_code if outcome.child is not None else None


def _indexes(plan: Plan, index: int) -> list[int]:
    """The indexes of the steps the step at `index` reads."""
    ids = [step["id"] for step in plan.steps]
    return [ids.index(dep) for dep in plan.deps[index]]


def _held_back(
    entry: dict[str, Any], *, result: StepResult, resend: Collection[str], reads_finished: bool
) -> dict[str, Any]:
    """`entry`, of a step left out of `resend`, as `do_not_retry`, so its own advice
    agrees with the plan's, saying why it is left out. A refused step's own diagnosis,
    its code, retry mode, wait and message, stays in the entry as `upstream`."""
    if result.id in resend:
        return entry
    entry = dict(entry)
    if result.state == "refused":
        entry["upstream"] = {
            key: entry[key]
            for key in ("code", "retry_mode", "retry_after_s", "message")
            if key in entry
        }
        entry.pop("retry_after_s", None)
    own_mode = (entry.get("upstream") or {}).get("retry_mode")
    if result.may_have_written:
        message = "Its chart may already exist; sending it again can write a second one."
    elif result.may_have_patched is not None:
        message = (
            f"Its patch may have landed on {result.may_have_patched}: read the component "
            "before any further edit."
        )
    elif own_mode == RetryMode.DO_NOT_RETRY.value:
        message = entry.get("message", "")
    elif own_mode == RetryMode.REFRESH_THEN_RETRY.value and reads_finished:
        message = (
            "It reads a finished step's frame, which a retry would pass unrefreshed: send "
            "it again with the steps it reads."
        )
    else:
        message = "A step it reads is not resent, so neither is this one."
    entry["retry_mode"] = RetryMode.DO_NOT_RETRY.value
    entry["message"] = message
    return entry


def _own_guidance(result: StepResult, *, reads: Sequence[str]) -> dict[str, Any]:
    """The retry mode, `fix` and message of a step that ended without a refusal of its
    own: skipped, or cut by the deadline. A refused step's come from its refusal."""
    if result.state == "skipped":
        return {
            "retry_mode": RetryMode.CORRECT_AND_RETRY.value,
            "message": f"Resend it with {', '.join(reads)}, which it reads.",
            "fix": {"step": result.id, "with": list(reads)},
        }
    if result.state != "not_run":
        return {}
    if result.may_have_written:
        return {
            "retry_mode": RetryMode.DO_NOT_RETRY.value,
            "message": "Its chart may already exist; sending it again can write a second one.",
            "fix": {"step": result.id},
        }
    if result.may_have_patched is not None:
        return {
            "retry_mode": RetryMode.DO_NOT_RETRY.value,
            "message": (
                f"Its patch may have landed on {result.may_have_patched}: read the component "
                "before any further edit."
            ),
            "fix": {"step": result.id},
        }
    return {
        "retry_mode": RetryMode.CORRECT_AND_RETRY.value,
        "message": "The call's deadline cut it. Narrow its frame, or send it again later.",
        "fix": {"step": result.id},
    }


def _summary(
    result: StepResult, refusal: Mapping[str, Any] | None, *, reads: Sequence[str]
) -> dict[str, Any]:
    """A step that did not end `ok`, for the envelope, with its own retry mode, `fix`
    and message: a refusal's, with its code and `retry_after_s`; a skipped step's, to
    resend it with the steps it `reads`; a cut step's, to narrow its frame or send it
    again later; or, for a create it sent that may have landed
    (`StepResult.may_have_written`), not to retry."""
    out: dict[str, Any] = {"id": result.id, "op": result.op, "state": result.state}
    out.update(_own_guidance(result, reads=reads))
    if refusal:
        out.update(
            {
                k: refusal[k]
                for k in ("code", "retry_mode", "retry_after_s", "fix")
                if refusal.get(k) is not None
            }
        )
        if refusal.get("message"):
            out["message"] = str(refusal["message"])[:_PROBLEM_CHARS]
    if result.reason:
        out["reason"] = result.reason
    if result.may_have_written:
        out["may_have_written"] = True
    if (component_id := result.may_have_patched) is not None:
        out["may_have_patched"] = component_id
    return out


# ----------------------------------------------------------------------------
# The tool


async def run_steps(
    arguments: Mapping[str, Any],
    *,
    catalogue: Catalogue,
    handlers: Mapping[str, OpHandler],
    executor: OpExecutor,
    line: StepLine | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
) -> ToolResult:
    """Check the plan `arguments` hold, and run it when it has no problem, under the
    call's deadline or, for a call with none, one of `deadline_s`. With `line`,
    each returned frame's digest ends with its `Next:` line, ordered for the plan's
    `goal`."""
    # An op the catalogue lacks, such as `chart` with no release admitted, is unknown.
    ops = [op for op in handlers if op in catalogue.ops]
    plan, problems = validate_plan(arguments, catalogue=catalogue, ops=ops)
    if problems:
        return steps_invalid(problems, catalogue)
    deadline = current_call_deadline() or CallDeadline.after(deadline_s)
    with use_call_deadline(deadline):
        results = await run_plan(plan, handlers=handlers, executor=executor, deadline=deadline)
        lines = (
            {}
            if line is None
            else await next_lines(plan, results, line=line, goal=_goal(arguments))
        )
    return render_plan(plan, results, catalogue=catalogue, next_of=lines)


class RunStepsTool(Tool):
    """The `run_steps` tool. Its description and input schema come from the catalogue,
    which `RunStepsListing` writes into each listing, since the catalogue is read from
    the mounted children once they have their tools."""

    _catalogue: CatalogueSource = PrivateAttr()
    _handlers: Mapping[str, OpHandler] = PrivateAttr()
    _executor: OpExecutor = PrivateAttr()
    _line: StepLine | None = PrivateAttr(default=None)
    _deadline_s: float = PrivateAttr(default=DEFAULT_DEADLINE_S)

    @classmethod
    def build(
        cls,
        *,
        catalogue: CatalogueSource,
        handlers: Mapping[str, OpHandler],
        executor: OpExecutor,
        line: StepLine | None = None,
        deadline_s: float = DEFAULT_DEADLINE_S,
    ) -> RunStepsTool:
        """The tool, running `handlers`' ops through `executor`, reading the
        catalogue from `catalogue`, and ending each returned frame's digest with the
        `Next:` line `line` renders. A call with no deadline of its own gets one of
        `deadline_s`."""
        tool = cls(
            name=RUN_STEPS,
            title="Run analysis steps",
            description="",
            parameters={"type": "object"},
            annotations=ToolAnnotations(
                title="Run analysis steps",
                read_only_hint=True,
                destructive_hint=False,
                open_world_hint=False,
            ),
        )
        tool._catalogue = catalogue
        tool._handlers = handlers
        tool._executor = executor
        tool._line = line
        tool._deadline_s = deadline_s
        return tool

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        return await run_steps(
            arguments,
            catalogue=await self._catalogue(),
            handlers=self._handlers,
            executor=self._executor,
            line=self._line,
            deadline_s=self._deadline_s,
        )


class RunStepsListing(Middleware):
    """Lists `run_steps` with the catalogue's description and input schema."""

    def __init__(self, *, catalogue: CatalogueSource) -> None:
        self._catalogue = catalogue

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        tools = await call_next(context)
        if not any(tool.name == RUN_STEPS for tool in tools):
            return tools
        catalogue = await self._catalogue()
        listed = {
            "description": catalogue.run_steps_description(),
            "parameters": catalogue.run_steps_schema(),
        }
        return [
            tool.model_copy(update=listed) if tool.name == RUN_STEPS else tool for tool in tools
        ]
