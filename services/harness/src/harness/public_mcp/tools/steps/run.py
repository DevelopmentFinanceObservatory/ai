"""`run_steps`: check a whole plan of ops, then run it in dependency order.

A plan is a list of at most `MAX_STEPS` steps, each `{id, op, args}`, an optional
`return`, the ids of the steps whose whole digest the answer carries (by default
every step no other step reads, `answer_steps`), and an optional `goal`, what the user
wants to find out, which orders the `Next:` line of each returned frame and reaches no
op. A `goal` that is no string is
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
refuses whole, `steps_invalid`, and runs nothing.

`run_plan` runs the steps as their references allow, at most `CONCURRENCY` at once,
under the call's deadline (`common.service.call_limit.current_call_deadline`), which each op
reads to bound its own work. Each step ends in one `StepState`: `ok`, `refused`,
`skipped` when a step it reads did not end `ok`, or `not_run` when the deadline passed
before it started or while it ran. Independent steps keep running when one refuses,
and the steps that finished return whatever the deadline cut. Nothing is retried. The
call owns every step: a call cancelled while steps wait or run cancels them all, so no
step starts after the call has ended.

`render_plan` writes the answer: a block per returned step that ran, `[id]`, its
digest, the frame it returned and the `Next:` line of that frame when the plan runs
with a `StepLine` (one line, and one Jev exchange, per returned frame, the facts reads
behind them shared and bounded by `plan_reads`). A plan that names no `return` also
prints the whole digest of every step no other step reads (`answer_steps`), since such
a step's result reaches the caller through this text alone: a ranking the caller asked
for is its ranking, not its first line. Only the last step's frame gets a `Next:`
line, so the Jev exchanges stay one per plan. A step another step reads feeds that
step, so it prints one line with its digest's lead, its frame and the caveats its
digest lists. A
plan with a step that did not end `ok` is an error: one line per such step with its
entry's whole message, and a closing line saying which steps to resend. Its envelope
rides in `structuredContent`, which `/mcp` moves into `_meta`, out of a model's view.
Each non-ok step's entry carries its code, retry
mode and `fix`: a refusal's; a skipped step's, to resend it with the steps it reads; a
cut step's, to narrow its frame or send it again later. `completed` maps each finished
step to its handle: a chart's `{component_id, write_token}`, another step's frame, null
for a step that returned neither.

The executor notes each write as it goes to the child
(`harness.public_mcp.ops.executor.note_write`): a create, or a patch of the component it
names. A step whose write's outcome nobody saw, cut by the deadline or refused with a
code other than those answered before a write is stored (`_PRE_WRITE_CODES`), says so: a
create `may_have_written`, since a create is idempotent only within one presentation-mcp
`create_component` call, which mints the `cmw_` write token dfo-apis
`assembler.pipeline.write.write_component` keys its replay on, so its chart may already
exist and sending the step again can write a second one; a patch `may_have_patched` its
component, and sending it again is safe.

The envelope's top level is derived from `fix.resend` alone, the steps a retry sends
again (`_resend_ids`): each refused step with a retry mode of its own that allows a
retry, skipped, or cut, whose reads are resent too or finished with a frame. Left out
are a step whose write may have landed, since a resent patch can undo a later edit and a
resent create can write a second chart; a `do_not_retry` step; a `refresh_then_retry`
step reading a finished step, whose frame a retry would pass unrefreshed; and the steps
reading any of them. The retry mode is `do_not_retry` when no step is resent, the resent
steps' when they share one, else `correct_and_retry`, with the largest `retry_after_s`
of the resent steps; `fix` is `resend`, with `"steps": "fewer"` when the deadline cut a
step and more than one is resent; the code and upstream code are the first resent
refused step's, else the first refused step's, else `steps_not_run` (`_coded`). An entry
left out of `fix.resend` is `do_not_retry`, saying why, and keeps the step's own
diagnosis as `upstream` (`_held_back`). A step reading a chart step as a frame is
refused with the plan (`validate_plan`), since a chart returns no frame.
`_meta["dfo/steps"]` lists every step as `{id, op, state, code, expansion, handle}` for
hosts and the eval, `expansion` naming the analysis verbs the step ran and `handle` the
frame pair or the `{component_id, revision}` it made.

A plan holds `min(CONCURRENCY, steps)` in-flight slots and draws one token per step
(`RUN_STEPS_COST`), admitted whole before it runs. Its ops run in process through an
`harness.public_mcp.ops.executor.OpExecutor`, so none is charged again.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, override

from analysis_mcp.digest.shared import LEAD_CHARS
from common.apis.move_facts import MoveFacts
from common.materialisation.records.record_verdict import RecordVerdict
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import COMPONENT_META_KEY, RESULT_CAVEATS_META_KEY, STEPS_META_KEY
from common.mcp.refusal import (
    RetryMode,
    internal_error_message,
    log_unexpected_error,
    refusal_meta,
)
from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.lists import joined
from common.reading.waits import wait_words
from common.service.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
    use_call_deadline,
)
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult
from mcp import types as mt
from mcp.types import TextContent, ToolAnnotations
from presentation_mcp.tools import current_view_support
from pydantic import PrivateAttr

from harness.public_mcp.catalogue import VERBS, Catalogue
from harness.public_mcp.ops.answers import public_refusal, refused_op
from harness.public_mcp.ops.executor import (
    OpExecutor,
    OpHandler,
    OpResult,
    WriteKind,
    recording_writes,
)
from harness.public_mcp.ops.refusals import stamped
from harness.public_mcp.server.admission import AdmissionCost, ToolCost
from harness.public_mcp.tools.chart.reply import STEP_NOT_SHOWN, show_instruction
from harness.public_mcp.tools.steps.labels import resolve_labels
from harness.public_mcp.tools.steps.validate import (
    GOAL,
    MAX_STEPS,
    RUN_STEPS,
    FrameArgument,
    Plan,
    StepRef,
    schema_problems,
    steps_invalid,
    validate_plan,
)

logger = logging.getLogger(__name__)
# How many steps run at once, which is also the most in-flight slots a plan holds.
CONCURRENCY = 2
# What a plan's answer closes with when a step's text names a write token: a chart
# step's line marks its token private and has no room to say what that means
# (`chart.reply._step_lead`), and anyone who sees a token can revise its chart.
TOKENS_LINE = "Keep write tokens out of replies."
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

type StepState = Literal["ok", "refused", "skipped", "not_run"]
_STATES: tuple[StepState, ...] = ("ok", "refused", "skipped", "not_run")


@dataclass(frozen=True, slots=True)
class FrameNotHeld:
    """dfo-apis holds no frame under the pair a step names: its snapshot or derived
    manifest answers 404."""


# The move facts over the frame a pair names, `None` when unknown, the verdict of a
# `spec_` frame's record read that refuses before any facts are read, or `FrameNotHeld`.
# The macros and `chart` both read them through
# `harness.public_mcp.tools.steps.macros.stated_facts`.
type FactsOf = Callable[
    [Mapping[str, str]], Awaitable[MoveFacts | RecordVerdict | FrameNotHeld | None]
]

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
    reads: dict[tuple[str, str], asyncio.Task[MoveFacts | RecordVerdict | FrameNotHeld | None]] = (
        field(default_factory=dict)
    )


# The reads of the plan whose `Next:` lines are being rendered (`next_lines`).
_LINE_READS: ContextVar[_LineReads | None] = ContextVar("run_steps_line_reads", default=None)


def plan_reads(facts_of: FactsOf) -> FactsOf:
    """`facts_of`, read once per frame and at most `CONCURRENCY` at once while
    `next_lines` renders one plan's lines, and as it is otherwise. A line that stops
    waiting leaves the read to the others that wait on it."""

    async def read(frame: Mapping[str, str]) -> MoveFacts | RecordVerdict | FrameNotHeld | None:
        shared = _LINE_READS.get()
        if shared is None:
            return await facts_of(frame)
        pair = (frame.get("spec_id", ""), frame.get("content_version", ""))
        if pair not in shared.reads:

            async def bounded() -> MoveFacts | RecordVerdict | FrameNotHeld | None:
                async with shared.gate:
                    return await facts_of(frame)

            shared.reads[pair] = asyncio.ensure_future(bounded())
        return await asyncio.shield(shared.reads[pair])

    return read


type CatalogueSource = Callable[[], Awaitable[Catalogue]]

# The `Next:` line of one returned step's frame: its result's `_meta`, the plan's
# `goal` as sent and its digest, to the line or `None`
# (`harness.public_mcp.tools.steps.next_projection.step_line`).
type StepLine = Callable[[Mapping[str, Any] | None, object, str], Coroutine[Any, Any, str | None]]


def plan_cost(arguments: Mapping[str, Any]) -> AdmissionCost:
    """A plan's admission cost: `min(CONCURRENCY, steps)` slots and one token per step,
    counting a plan that is no list of steps as one and one longer than `MAX_STEPS` as
    `MAX_STEPS`, since validation refuses both."""
    steps = arguments.get("steps")
    count = min(max(len(steps), 1), MAX_STEPS) if isinstance(steps, list) else 1
    return AdmissionCost(slots=min(CONCURRENCY, count), tokens=count)


RUN_STEPS_COST = ToolCost(most=AdmissionCost(slots=CONCURRENCY, tokens=MAX_STEPS), of=plan_cost)


def _goal(arguments: Mapping[str, Any]) -> str | None:
    """The plan's `goal`, `None` when it sends none or sends one that is no string,
    which is advice and is dropped."""
    goal = arguments.get(GOAL)
    return goal if isinstance(goal, str) else None


def argument_problems(schema: Mapping[str, Any], args: Any) -> list[dict[str, str]]:
    """`schema_problems` of a tool's own arguments, each as `{field, say}`. A tool's
    refusal is one `request_invalid` and names no step, so neither is repeated."""
    return [
        {"field": found["field"], "say": found["say"]}
        for found in schema_problems(schema, args, prefix="")
    ]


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
    # The write the step's op sent (`harness.public_mcp.ops.executor.note_write`), noted as it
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
        analysis verbs it ran, and leaves out the reads and writes, which are no ops. Its
        `handle` is what a finished step made (`_account_handle`)."""
        result = self.result
        return {
            "id": self.id,
            "op": self.op,
            "state": self.state,
            "code": None if result is None else result.code,
            "expansion": [] if result is None else [t for t in result.expansion if t in VERBS],
            "handle": None if result is None or not result.ok else _account_handle(result),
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
                if not isinstance(arguments, OpResult):
                    arguments = await resolve_labels(step["op"], arguments, executor)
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
    answers: Collection[str] | None = None,
) -> ToolResult:
    """The answer to a plan that ran. Each step in `answers` that ran prints as a block,
    `[id]`, its digest, its frame line and its `Next:` line in `next_of`, by step id;
    `answers` defaults to the plan's returned steps. Any other step that ran prints one
    line, its digest's lead, frame and caveats (`_ok_line`), the statement of a change's
    one-year members only where no step that reads it states it. A plan with a step that did not end `ok` is an error: it opens
    with the count of each state, prints one line per step that did not end `ok` with
    its entry's message (`_failed_line`), and closes with the line saying which steps
    to resend (`_resend_guidance`). Its envelope, with a top level derived from the
    steps to resend alone (`_resend_ids`, `_coded`), each finished step's handle as
    `completed` (`_handle`) and an entry for each other step with its own refusal, rides
    in `structuredContent`, which `/mcp` moves into `_meta`
    (`harness.public_mcp.server.middleware.shape_result`), so a model reads each step's
    message on its line alone. A step's refusal is its op's own (`_public_refusal`). An
    answer closes with one line saying how to show the charts its steps left not shown
    yet, and to keep write tokens out of replies where a step names one (`_closing`)."""
    next_of = next_of or {}
    answers = plan.returns if answers is None else answers
    refusals = {result.id: _public_refusal(result, catalogue) for result in results}
    stating = [_one_year_messages(result.result) for result in results]
    ok_lines = [
        _ok_line(
            result,
            one_year=[]
            if any(
                said and result.id in deps for said, deps in zip(stating, plan.deps, strict=True)
            )
            else own,
        )
        for result, own in zip(results, stating, strict=True)
        if result.state == "ok" and result.id not in answers
    ]
    blocks = [
        _block(step, outcome, next_of.get(step)) for step, outcome in _returned(answers, results)
    ]
    meta: dict[str, Any] = {STEPS_META_KEY: [r.account() for r in results]}
    closing = _closing(results)
    if all(r.state == "ok" for r in results):
        text = "\n\n".join([*(["\n".join(ok_lines)] if ok_lines else []), *blocks, *closing])
        return ToolResult(content=[TextContent(type="text", text=text)], meta=meta)
    resend = _resend_ids(plan, results, refusals)
    coded = _coded(results, resend)
    code = _code_of(coded) if coded is not None else "steps_not_run"
    completed = {r.id: _handle(r.result) for r in results if r.state == "ok"}
    reads_finished = {
        r.id: any(results[i].state == "ok" for i in _indexes(plan, index))
        for index, r in enumerate(results)
    }
    entries = {
        r.id: _held_back(
            _summary(r, refusals[r.id], reads=sorted(plan.deps[index])),
            result=r,
            resend=resend,
            reads_finished=reads_finished[r.id],
        )
        for index, r in enumerate(results)
        if r.state != "ok"
    }
    guidance = _resend_guidance(
        results, resend, entries, reads_finished=any(reads_finished[step] for step in resend)
    )
    envelope = {
        "code": code,
        **guidance,
        **({"completed": completed} if completed else {}),
        "steps": list(entries.values()),
    }
    counts = {state: sum(r.state == state for r in results) for state in _STATES}
    head = "run_steps: " + ", ".join(f"{n} {state}" for state, n in counts.items() if n) + "."
    lines = [head, *ok_lines, *(_failed_line(r, entries[r.id]) for r in results if r.state != "ok")]
    text = "\n\n".join(["\n".join(lines), *blocks, guidance["message"], *closing])
    upstream = _upstream_code_of(coded) if coded is not None else None
    meta.update(refusal_meta(code=code, upstream_code=upstream))
    return ToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=envelope,
        meta=meta,
        is_error=True,
    )


def _closing(results: Sequence[StepResult]) -> list[str]:
    """The line a plan's answer closes with, as a list of none or one: how to show a
    chart a step left not shown yet, on this client (`chart.reply.show_instruction`),
    and `TOKENS_LINE` where a step's text names a write token."""
    sentences = []
    if any(_not_shown(r) for r in results):
        sentences.append(show_instruction(current_view_support()))
    if any(_names_token(r) for r in results):
        sentences.append(TOKENS_LINE)
    return [" ".join(sentences)] if sentences else []


def _not_shown(result: StepResult) -> bool:
    """Whether the step drew a chart its line says is not shown yet."""
    outcome = result.result
    if result.state != "ok" or outcome is None or outcome.component is None:
        return False
    return STEP_NOT_SHOWN in outcome.text.split("\n", 1)[0]


def _names_token(result: StepResult) -> bool:
    """Whether the step's text names the write token of the component it wrote, as a
    chart create's does (`chart.reply._step_lead`)."""
    outcome = result.result
    if result.state != "ok" or outcome is None or outcome.component is None:
        return False
    token = outcome.component.get("write_token")
    return bool(token) and f"write_token={token}" in outcome.text


def _block(step: str, outcome: OpResult, next_line: str | None) -> str:
    """A returned step's block: `[id]`, its digest, the frame it returned and its
    `Next:` line."""
    parts = [f"[{step}]", outcome.text.strip()]
    if outcome.frame_ref is not None:
        parts.append(_frame_text(outcome.frame_ref))
    if next_line:
        parts.append(next_line)
    return "\n".join(part for part in parts if part)


def _frame_text(frame: Mapping[str, str]) -> str:
    return frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"])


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
    reads_finished: bool,
) -> dict[str, Any]:
    """The top level of a failed plan, derived from the steps to send again, `resend`,
    alone: `do_not_retry` when none can be, the resent steps' retry mode when they share
    one, else `correct_and_retry`, with the largest `retry_after_s` of their entries
    when one has a delay; `fix` names `resend`, and `"steps": "fewer"` when the deadline
    cut a step and more than one is resent, so they go over more than one call. Its
    `message` is the answer's closing line: which steps to resend, with each finished
    step's frame in place of its id when a resent step `reads_finished` steps, how long
    to wait, and which steps are left out.
    Each step's own code, retry mode, wait and `fix` stay in its entry (`_summary`)."""
    left = [r.id for r in results if r.state != "ok" and r.id not in resend]
    fewer = len(resend) > 1 and any(r.state == "not_run" for r in results)
    delays = [
        delay
        for step in resend
        if (delay := entries.get(step, {}).get("retry_after_s")) is not None and delay > 0
    ]
    if resend:
        lines = "its line says" if len(resend) == 1 else "their lines say"
        finished = (
            ", with each finished step's frame, printed on its line, in place of its id"
            if reads_finished
            else ""
        )
        message = f"Resend {joined(resend)}{finished}, corrected as {lines}."
        if fewer:
            message += " The deadline passed, so send fewer steps per call."
        if delays:
            message += f" Wait {wait_words(max(delays))} first."
    else:
        message = "No step can be resent as it stands."
    if left:
        verb = "is" if len(left) == 1 else "are"
        message += f" {joined(left)} {verb} not resent; each line says why."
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


def _account_handle(outcome: OpResult) -> dict[str, Any] | None:
    """What a finished step made, as `_meta["dfo/steps"]` names it: the
    `{component_id, revision}` of the component a chart wrote or read, else the frame
    pair it returned, `None` for neither. The write token stays out."""
    component = (outcome.meta or {}).get(COMPONENT_META_KEY)
    if outcome.component is not None and isinstance(component, Mapping):
        return dict(component)
    return None if outcome.frame_ref is None else dict(outcome.frame_ref)


def _handle(outcome: OpResult | None) -> Mapping[str, str] | None:
    """A finished step's handle: the component a chart wrote, else the frame it
    returned, `None` when it returned neither."""
    if outcome is None:
        return None
    return outcome.component or outcome.frame_ref


def _returned(
    returns: Collection[str], results: Sequence[StepResult]
) -> list[tuple[str, OpResult]]:
    """The steps of `returns` that ended `ok`, in plan order, each as its id and
    result."""
    return [
        (result.id, result.result)
        for result in results
        if result.id in returns and result.state == "ok" and result.result is not None
    ]


def answer_steps(plan: Plan, arguments: Mapping[str, Any]) -> list[str]:
    """The steps whose whole digest the answer carries: those the plan's `return`
    names, or with no `return`, every step no other step reads, in plan order. The last
    step is always one of them, and a step another step reads feeds that step."""
    if arguments.get("return") is not None:
        return list(plan.returns)
    read = set().union(*plan.deps)
    return [step["id"] for step in plan.steps if step["id"] not in read]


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
                for step, outcome in _returned(plan.returns, results)
            }
    finally:
        _LINE_READS.reset(token)
        for read in shared.reads.values():
            read.cancel()
        await asyncio.gather(*shared.reads.values(), return_exceptions=True)
    return {step: rendered for step, task in tasks.items() if (rendered := task.result())}


def _public_refusal(result: StepResult, catalogue: Catalogue) -> dict[str, Any] | None:
    """The refusal a step that refused answers: its op's own, a child's converted
    (`harness.public_mcp.ops.answers.public_refusal`), naming the op and its arguments
    (`harness.public_mcp.ops.refusals.stamped`); `None` for a step that did not refuse."""
    outcome = result.result
    if outcome is None or outcome.ok:
        return None
    converted = public_refusal(outcome, name=result.op)
    accepted = (
        list(catalogue.op_schema(result.op)["properties"]) if result.op in catalogue.schemas else []
    )
    return stamped(converted.refusal or {}, kind="op", name=result.op, accepted=accepted)


def _one_year_messages(outcome: OpResult | None) -> list[str]:
    """What an op's result says of the members behind its change with a figure in one of
    the two years alone (`ONE_YEAR_MEMBERS`); empty for a result that says nothing."""
    warnings = (outcome.structured_content or {}).get("warnings") if outcome is not None else None
    return [
        str(warning["message"])
        for warning in warnings or ()
        if isinstance(warning, Mapping) and warning.get("code") == ONE_YEAR_MEMBERS
    ]


def _ok_line(result: StepResult, *, one_year: Sequence[str]) -> str:
    """A step that ran and is not returned: `- {id} ({op}): {lead}. Frame: ...`, with
    `one_year`, every caveat its digest lists and its warnings state in words before the
    frame, so the frame pair ends the line."""
    outcome = result.result
    assert outcome is not None
    line = f"- {result.id} ({result.op}): {_lead(outcome)}"
    caveats = [
        *one_year,
        *map(str, (outcome.meta or {}).get(RESULT_CAVEATS_META_KEY) or ()),
        *(w.detail for w in outcome.warnings if w.detail),
    ]
    if caveats:
        line += f" Caveats: {' | '.join(caveats).removesuffix('.')}."
    if outcome.frame_ref is not None:
        line += f" {_frame_text(outcome.frame_ref)}"
    return line


def _failed_line(result: StepResult, entry: Mapping[str, Any]) -> str:
    """A step that did not end `ok`: `- {id} ({op}) {state}: {message}`, the whole
    message its entry in the envelope carries, since the model reads no envelope, the
    code left to the envelope. A refused step held back from the resend states its own
    refusal before why it is held back (`_held_back`)."""
    message = str(entry.get("message") or result.reason)
    own = (entry.get("upstream") or {}).get("message")
    if own and own != message:
        message = f"{own} {message}"
    return f"- {result.id} ({result.op}) {result.state}: {message}"


def _lead(outcome: OpResult) -> str:
    """A finished step's lead: its digest's first line, ending in a full stop, or in
    " ..." where it is cut. A line past `LEAD_CHARS` is cut at a word, so a cut figure
    reads as cut. A chart's first line is kept as the chart wrote it:
    `chart.reply._step_lead` already bounds it the same way, cutting only what the
    chart shows, since its handles and the clause naming the call that shows it can
    pass `LEAD_CHARS` on their own."""
    first = outcome.text.strip().split("\n", 1)[0]
    if outcome.component is not None:
        return first
    if len(first) > LEAD_CHARS:
        return f"{first[:LEAD_CHARS].rsplit(' ', 1)[0].rstrip(':.,; ')} ..."
    first = first.rstrip(":. ")
    return f"{first}." if first else ""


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
            out["message"] = str(refusal["message"])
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
        return steps_invalid(problems)
    deadline = current_call_deadline() or CallDeadline.after(deadline_s)
    with use_call_deadline(deadline):
        results = await run_plan(plan, handlers=handlers, executor=executor, deadline=deadline)
        lines = (
            {}
            if line is None
            else await next_lines(plan, results, line=line, goal=_goal(arguments))
        )
    return render_plan(
        plan, results, catalogue=catalogue, next_of=lines, answers=answer_steps(plan, arguments)
    )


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
