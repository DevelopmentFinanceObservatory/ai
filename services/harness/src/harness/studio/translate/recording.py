"""The Studio recording executor and surface: the per-segment records of tool calls and their Activity details."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from common.apis.components import COMPONENT_ID
from common.mcp.refusal import RetryMode, refusal_code
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY

from harness.agents.host.events import StepSettled
from harness.cards.frames.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    ProvenanceStore,
    SourceName,
    retrieval_frame_ref,
)
from harness.cards.plan_card.sentences import failure_sentence
from harness.graph.nodes.switch import APPLY_CHOICE_STEP_TOOL
from harness.graph.seeds import SEED_STEP_TOOL, SEEDS_STEP_ID
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.artifacts import declared_ranked_before_limit
from harness.pipeline.execution.outcomes import RefusalKind
from harness.pipeline.execution.records import current_step_id
from harness.pipeline.surface.arguments import step_verb
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.studio.clients.summaries import retrieval_summary
from harness.studio.translate.details import (
    SEED_UNUSED,
    SEEDS_UNUSED,
    STEP_DETAIL_CAP,
    facts,
    result_detail,
    step_label,
)
from harness.studio.translate.fatal import failure_detail
from harness.tools.charts import current_chart_entry
from harness.turn.conversation.store.store import StudioStore
from harness.turn.executor import Executor
from harness.turn.slots.frames import PlanStepRef
from harness.wire.base import ErrorCode

logger = logging.getLogger(__name__)


# What a user reads when a stream ends with its turn left as stored: the
# lease is another instance's, or its closing write did not commit
# (`harness.studio.stream.stream`).
SEGMENT_LOST_DETAIL = failure_sentence(ErrorCode.TRANSIENT_UNAVAILABLE, RetryMode.RETRY_AFTER_DELAY)


# The arguments a call record leaves out: the write token, a grant the
# platform issued, and the card's frame, the executor's own hint that it
# strips before sending (`harness.studio.clients.executor.McpExecutor`).
_UNRECORDED_ARGS = frozenset({WRITE_TOKEN_KEY, CARD_FRAME_KEY})


@dataclass
class ExecutorRecord:
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    duration_ms: int
    # Which conversation's turn made the call (the request-scoped identity,
    # captured at call time). The wrapper is per-runner and shared across
    # conversations, whose turns run concurrently; the tag keeps one
    # conversation's translator from draining another's records.
    conversation: str
    # The step this record is for, read off `harness.pipeline.execution.records.current_step_id`
    # at call time, or a seed step's id (`RecordingExecutor.record_step`);
    # `None` for a call outside a plan, such as an orchestrator tool's. A
    # plan step's own call through the surface is not recorded
    # (`RecordingSurface.call_tool`).
    step_id: str | None = None
    # Stamped by `RecordingExecutor.land_component` right after the write
    # it belongs to returns (`make_charts`, `harness.tools.charts`), for
    # a write the executor returned as drawn (`McpExecutor` refuses a stored
    # card it cannot read). Not a decision; the landing happens later, at
    # drain time, when `_component_frames` reads it. `False` (its default) for every record
    # that never became a `land_component` call: a surface record, or a
    # write whose component failed validation.
    land: bool = False
    # The write token a create returned, taken off its result before anyone
    # reads it (`RecordingExecutor._take_write_token`), for the stream's
    # owner to keep in the conversation with the card.
    write_token: str | None = None
    # The lineage of the frame a drawn card rests on, taken off its result
    # with the write token, which the card's write commits with the card.
    card_lineage: CardLineage | None = None
    # The `make_charts` call and chart entry a write drew, read off
    # `harness.tools.charts.current_chart_entry` at call time; `None`
    # for a call outside `make_charts`.
    chart_entry: tuple[str, int] | None = None
    # Stamped with `land`: the plan step whose result the frame the card
    # draws was registered as, None for a frame registered outside a plan's
    # hand-back or one two steps gave (`harness.turn.slots.frames.frame_plan_ref`).
    plan_step: PlanStepRef | None = None
    # Stamped with `land`: the spec_id the model fetched the card's frame by, None for a
    # frame no `fetch` registered.
    part: str | None = None
    # Stamped by `RecordingExecutor.supersede_write` on a refused write that
    # `make_charts` sent once more as another card: the second write's record
    # stands for the card, so this one shows no step.
    superseded: bool = False


# The token of the segment the running task's calls belong to (`_Records.open`).
current_segment: ContextVar[object | None] = ContextVar("studio_segment", default=None)
# `_Records.append`'s mark for a record written with no segment check, the
# default of its `segment` argument. A caller that passes it writes
# synchronously inside its turn's segment, so the stream's owner cannot close
# the segment in between.
_IN_SEGMENT = object()


class _Records:
    """Records by conversation, in the order their calls finished: an
    append-only queue that the task running a segment fills and that the
    segment's stream owner alone drains (`take`). `count` is how many records
    a conversation has had appended, which an event carries
    (`EventRecords`), so that the owner takes exactly the records made
    before it. The counts never start afresh while the segment's stream
    owner runs: an event still queued holds a count from before any drain,
    so a count reused after a drain emptied the queue would hand that
    event a record made after it. Once the owner ends, no event of the
    segment is left to drain, and `forget` drops the conversation's records
    and counts.

    A call is recorded under the segment it was made in: `open` starts a
    conversation's segment with a token of its own, which the task running it,
    and every task it spawns, carries (`current_segment`), and `forget` ends
    it. A call made under a token that is not the conversation's running one,
    such as a read an ended segment left running, or under none, is dropped on
    `append`, so it reaches no other segment's drain."""

    def __init__(self) -> None:
        self.items: list[ExecutorRecord] = []
        self._appended: dict[str, int] = {}
        self._taken: dict[str, int] = {}
        # Each conversation's running segment, a token `open` makes and `forget` ends.
        self._segments: dict[str, object] = {}

    def open(self, conversation: str, segment: object) -> None:
        """Start `segment`, the token of the conversation's segment that begins."""
        self._segments[conversation] = segment

    def running(self, conversation: str) -> object | None:
        """The token of the conversation's running segment, None when none runs."""
        return self._segments.get(conversation)

    def append(self, record: ExecutorRecord, *, segment: object = _IN_SEGMENT) -> None:
        """Append `record`, made under the token `segment`, unless that is not the
        conversation's running segment. A record appended with `_IN_SEGMENT` is not
        checked."""
        conversation = record.conversation
        if segment is not _IN_SEGMENT and (
            segment is None or self.running(conversation) is not segment
        ):
            logger.debug(
                "dropped a %s record of conversation %r made outside its running segment",
                record.tool,
                conversation,
            )
            return
        self.items.append(record)
        self._appended[conversation] = self._appended.get(conversation, 0) + 1

    def count(self, conversation: str) -> int:
        return self._appended.get(conversation, 0)

    def forget(self, conversation: str) -> None:
        """Drop this conversation's records and counts, and end its segment."""
        self.items = [record for record in self.items if record.conversation != conversation]
        self._appended.pop(conversation, None)
        self._taken.pop(conversation, None)
        self._segments.pop(conversation, None)

    def take(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        """This conversation's records, preserving order: every one, or the
        ones appended before its `upto`th."""
        mine = [record for record in self.items if record.conversation == conversation]
        taken = self._taken.get(conversation, 0)
        count = len(mine) if upto is None else max(0, min(len(mine), upto - taken))
        took = mine[:count]
        kept = {id(record) for record in mine[count:]}
        self.items = [
            record
            for record in self.items
            if record.conversation != conversation or id(record) in kept
        ]
        self._taken[conversation] = taken + count
        return took


def _raised_refusal(exc: BaseException) -> dict[str, Any]:
    """The refusal a failed step shows for a call that raised, with the
    exception's class and text as its message, or `cancelled` for one stopped
    mid-flight."""
    if isinstance(exc, asyncio.CancelledError):
        return {
            "code": ErrorCode.CANCELLED.value,
            "retry_mode": "do_not_retry",
            "fix": None,
            "message": "the call was stopped before it returned",
        }
    return {
        "code": HarnessCode.RAISED.value,
        "retry_mode": "retry_after_delay",
        "fix": None,
        "message": f"{type(exc).__name__}: {exc}"[:STEP_DETAIL_CAP],
    }


class RecordingExecutor:
    """Wraps the injected executor so every call becomes wire progress.

    The graph's nodes make their calls in-node and report no call as an
    event, so per-call progress comes from here. The wrapper is per-runner
    (the graph closes over it) while turns of DIFFERENT conversations run
    concurrently, so every record is tagged with the conversation that made
    it and drained by tag. Within one conversation the lock serialises turns
    and the graph runs nodes sequentially.

    `store` is where the translator writes the cards a drain lands.
    """

    def __init__(self, executor: Executor, *, store: StudioStore) -> None:
        self._executor = executor
        self._store = store
        self._records = _Records()

    @property
    def store(self) -> StudioStore:
        return self._store

    def land_component(
        self,
        component: dict[str, Any],
        *,
        plan_step: PlanStepRef | None = None,
        part: str | None = None,
    ) -> None:
        """The synchronous stamping capability `make_charts` calls right after
        `write_component` returns, with no `await` in between. Stamps `land`
        onto this call's own recorded write (matched by identity: the record
        whose result carries this exact `component` object) so
        `_component_frames` can perform the landing later, at drain time.
        `plan_step`, the plan step the card's frame was registered from
        (`harness.turn.slots.frames.frame_plan_ref`), is stamped beside it, as is
        `part`, the spec_id the model fetched the frame by.
        Never touches the conversation itself; a component with no matching
        record (this capability called directly, not through `__call__`
        first) leaves nothing to stamp and is silently a no-op."""
        if (record := self._record_for(component)) is not None:
            record.land = True
            record.plan_step = plan_step
            record.part = part

    def supersede_write(self, result: dict[str, Any]) -> None:
        """The synchronous capability `make_charts` calls right after a refused
        `write_component` returns, with no `await` in between, when it sends the
        card once more without the change the platform refused. Stamps
        `superseded` onto that call's own record (matched by identity: the
        record whose result is this exact `result` object), so the drain shows
        no step for it (`Translator._unshown`) and the retry's record alone
        stands for the card. A result with no matching record is a no-op."""
        for record in reversed(self._records.items):
            if record.result is result:
                record.superseded = True
                return

    def _record_for(self, component: dict[str, Any]) -> ExecutorRecord | None:
        """The latest record whose result carries this exact `component`
        object, matched by identity, or `None`."""
        for record in reversed(self._records.items):
            if record.result.get("component") is component:
                return record
        return None

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run the call and record it; a call that raises is recorded as failed, then re-raised.

        `BaseException`, so a call cancelled mid-flight (a sibling `seed`
        mint stopped by another's failure) closes its step too.
        """
        started = time.monotonic()
        segment = current_segment.get()
        try:
            result = await self._executor(tool=tool, args=args, on_progress=on_progress)
        except BaseException as exc:
            self._record(
                tool,
                args,
                {"outcome": "refusal", "refusal": _raised_refusal(exc)},
                started=started,
                segment=segment,
            )
            raise
        token = self._take_write_token(tool=tool, args=args, result=result)
        lineage = result.pop(CARD_LINEAGE_KEY, None)
        self._record(
            tool,
            args,
            result,
            started=started,
            write_token=token,
            card_lineage=lineage,
            segment=segment,
        )
        return result

    def record_step(
        self, *, tool: str, args: dict[str, Any], result: dict[str, Any], step_id: str
    ) -> None:
        """Record step `step_id`, work the caller did without calling the executor, with `result`.

        An optional capability `harness.graph`'s `seed` node probes for with
        `getattr`, as `make_charts` probes for `land_component`: the node
        resolves the seeds through data-mcp, off the executor, and refuses the
        ones it cannot use, and each of those still shows as a step.
        """
        self._record(
            tool,
            args,
            result,
            started=time.monotonic(),
            step_id=step_id,
            segment=current_segment.get(),
        )

    def _record(
        self,
        tool: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        started: float,
        step_id: str | None = None,
        write_token: str | None = None,
        card_lineage: CardLineage | None = None,
        segment: object | None,
    ) -> None:
        """Record one call; its step is `step_id`, or the current step when that is `None`.
        A call that began in `segment`, ended since (`_Records.forget`), is dropped."""
        self._records.append(
            ExecutorRecord(
                tool=tool,
                args={key: value for key, value in args.items() if key not in _UNRECORDED_ARGS},
                result=result,
                duration_ms=int((time.monotonic() - started) * 1000),
                conversation=current_conversation_id.get(),
                step_id=step_id if step_id is not None else current_step_id.get(),
                write_token=write_token,
                card_lineage=card_lineage,
                chart_entry=current_chart_entry.get(),
            ),
            segment=segment,
        )

    def _take_write_token(
        self, *, tool: str, args: dict[str, Any], result: dict[str, Any]
    ) -> str | None:
        """Move a create's write token off `result`, before the record, the
        graph or the Edit Card route can read the result, into the call's
        record (`ExecutorRecord.write_token`). The token is the grant
        `harness.studio.edit` needs to revise that component. The stream's
        owner keeps it in the conversation with the card. A `/v2` component
        (`COMPONENT_ID`) has no token and is revised without one. Any other
        successful create that returns no token is logged at error level,
        since that card is rebuilt as a new card on its next edit."""
        token = result.pop(WRITE_TOKEN_KEY, None)
        component = result.get("component")
        if not isinstance(component, dict):
            return None
        if not token:
            component_id = component.get("component_id")
            native = isinstance(component_id, str) and COMPONENT_ID.fullmatch(component_id)
            if tool == "write_component" and "component_id" not in args and not native:
                logger.error(
                    "write_component created component_id=%r in conversation=%r with no "
                    "write token; its next edit will rebuild it as a new card",
                    component_id,
                    current_conversation_id.get(),
                )
            return None
        return str(token)

    def write_token(self, component: dict[str, Any]) -> str | None:
        """The write token of the recorded write that returned `component`
        (matched by identity, as `land_component` matches), read without
        taking the record."""
        record = self._record_for(component)
        return record.write_token if record is not None else None

    def card_lineage(self, component: dict[str, Any]) -> CardLineage | None:
        """The frame lineage of the recorded write that returned `component`
        (matched by identity, as `write_token` matches)."""
        record = self._record_for(component)
        return record.card_lineage if record is not None else None

    def count(self, conversation: str) -> int:
        """How many records this conversation has had appended (`_Records`)."""
        return self._records.count(conversation)

    def drain(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        """Take (only) this conversation's records, preserving order: every
        one, or those appended before its `upto`th (`_Records.take`)."""
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        """Start the conversation's segment `segment` (`_Records.open`)."""
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Drop this conversation's records and counts once its segment's
        stream owner has ended, and end the segment (`_Records.forget`)."""
        self._records.forget(conversation)


def _surface_call_outcome(tool: str, result: ToolCallResult) -> dict[str, Any]:
    """A `ToolCallResult` in the outcome grammar `Translator._drain_recorder` reads.

    A successful `get_data` call's summary is its version's one line, the
    one a direct fetch shows (`harness.studio.clients.summaries.retrieval_summary`). Any
    other successful
    call has no summary, since its plan step's label already says what it
    did, and states the `rows` its result holds when its structured content
    counts them, as an analysis verb's does, with the `ranked_before_limit`
    of a limited ranking. The digest text is written for the model and names
    dcids and dimension keys, so it never becomes the summary.

    A refusal carries `code`, `retry_mode`, `fix` and `message`, read off
    `structured_content`, the machine-readable half of the result. The digest
    text serves only as the last-resort `message` for a refusal that carries
    no structured body at all (a fastmcp argument-validation error, which
    fails before the tool itself runs and so states nothing but the exception
    text). The refusal omits `origin` and `advice`, so it reads as
    unattributed; `refusal_outcome` (`harness.studio.clients.executor`) states both.
    """
    body: dict[str, Any] = result.structured_content or {}
    if not result.is_error and tool == "get_data":
        return {"outcome": "ok", "frame_refs": [], "summary": retrieval_summary(body)}
    if not result.is_error:
        counted: dict[str, int] = {}
        if isinstance(body.get("rows"), int):
            counted["rows"] = body["rows"]
        if (ranked := declared_ranked_before_limit(body)) is not None:
            counted["ranked_before_limit"] = ranked
        return {"outcome": "ok", "frame_refs": [], "summary": None, **counted}
    return {
        "outcome": "refusal",
        "refusal": {
            "code": refusal_code(body) or HarnessCode.UNSPECIFIED.value,
            "retry_mode": str(body.get("retry_mode") or "do_not_retry"),
            "fix": body.get("fix") if isinstance(body.get("fix"), dict) else None,
            "message": str(body.get("message") or result.text),
        },
    }


class RecordingSurface:
    """Wraps a `ToolSurface` so every call outside a plan step is recorded.

    Mirrors `RecordingExecutor`: the `execute` node runs
    `harness.pipeline.execution.entry.execute_approved_plan` against this wrapper instead of the
    bare `ToolSurface`, and the orchestrator's own calls, such as a skill
    read, run through it too. Each call outside a plan step is timed and
    recorded, tagged with the conversation that made it, the same
    discipline `RecordingExecutor` uses for the scripted `Executor`, and
    becomes a frame of its own. A plan step's call is not recorded: the
    executor's ending of the step states its line (`Translator._settled`).
    `list_tools` passes straight through.

    Beyond recording:

    - A `get_data` step's manifest is written into `provenance`
      (`harness.cards.frames.provenance.ProvenanceStore`), the same store
      `harness.studio.clients.executor.McpExecutor._get_data` writes on the direct-fetch
      path, so a component assembled from a plan step's frame carries real
      provenance instead of being withheld for want of a manifest.
    """

    def __init__(self, surface: ToolSurface, *, provenance: ProvenanceStore | None = None) -> None:
        self._surface = surface
        self._provenance = provenance
        self._records = _Records()
        # The latest approved plan's label for each step, by conversation
        # (this wrapper is per-runner and shared across conversations, the
        # same reason `_records` is conversation-tagged): the Activity feed
        # names a plan step's line with it.
        self._step_labels: dict[str, dict[str, str]] = {}
        # The plan card's step each workflow step runs for, by conversation
        # (`harness.cards.plan_card.steps.card_steps`). An Activity line names it as its plan step.
        self._card_steps: dict[str, dict[str, str]] = {}

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        started = time.monotonic()
        segment = current_segment.get()
        try:
            result = await self._surface.call_tool(
                op=op, arguments=arguments, on_progress=on_progress
            )
        except ToolSurfaceUnavailableError as exc:
            # The call never reached the server, or its answer never came
            # back: with no `ToolCallResult` there is nothing for
            # `_surface_call_outcome` to read, but the attempt still shows,
            # as a failed line of its own.
            self._record(
                op,
                arguments,
                {
                    "outcome": "refusal",
                    "refusal": {
                        "code": RefusalKind.TRANSPORT_FAILED.value,
                        "retry_mode": "retry_after_delay" if exc.retryable else "do_not_retry",
                        "fix": None,
                        "message": str(exc)[:STEP_DETAIL_CAP],
                    },
                },
                started=started,
                segment=segment,
            )
            raise
        if self._provenance is not None and op == "get_data" and not result.is_error:
            self._remember_manifest(
                dict(result.structured_content or {}), requested_spec_id=arguments.get("spec_id")
            )
        self._record(
            op,
            arguments,
            _surface_call_outcome(op, result),
            started=started,
            segment=segment,
        )
        return result

    def _record(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: dict[str, Any],
        *,
        started: float,
        segment: object | None,
    ) -> None:
        """Record one finished call outside a plan step, unless it began in
        `segment`, ended since (`_Records.forget`)."""
        if current_step_id.get() is not None:
            return
        self._records.append(
            ExecutorRecord(
                tool=tool,
                args=dict(arguments),
                result=result,
                duration_ms=int((time.monotonic() - started) * 1000),
                conversation=current_conversation_id.get(),
            ),
            segment=segment,
        )

    def _remember_manifest(
        self, manifest: dict[str, Any], *, requested_spec_id: Any = None
    ) -> None:
        """Write a successful `get_data` step's manifest into `provenance`,
        with the spec_id the step asked for when it is known.

        Through `ProvenanceStore.put_retrieval`, as
        `harness.studio.clients.executor.McpExecutor._get_data` writes it, so the two writers agree
        on where a manifest lives regardless of which path retrieved it.
        """
        assert self._provenance is not None  # guarded by the caller
        self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=requested_spec_id if isinstance(requested_spec_id, str) else None,
        )

    async def restore_retrievals(self, results: Sequence[Mapping[str, Any]]) -> None:
        """Write each `get_data` result in `results` into `provenance` as
        `call_tool` writes a step's own. A run carried on from its record (`harness.graph.nodes.resume`)
        passes the results it sealed its inputs from
        (`harness.pipeline.execution.ledger.RunLedger.retrievals`), so its frames rest on the
        same lineage as a run that never left its turn. A no-op when
        `provenance` was never given, and for a result whose lineage
        `provenance` already holds, as a run computed in this process does."""
        if self._provenance is None:
            return
        conversation = current_conversation_id.get()
        for result in results:
            held = self._provenance.get(conversation=conversation, **retrieval_frame_ref(result))
            if held is not None:
                continue
            self._remember_manifest(dict(result))

    def link_evidence(
        self,
        *,
        frame_ref: Mapping[str, str | None],
        evidence_frame_refs: Sequence[Mapping[str, str | None]],
        stat_var_count: int | None,
        carried_frame_refs: Sequence[Mapping[str, str | None]],
        summed_reads: Sequence[Mapping[str, Any]] = (),
        warnings: Sequence[Mapping[str, Any]] = (),
        source_names: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Write `frame_ref`'s lineage from the retrieval frames in `evidence_frame_refs`.

        A terminal frame is usually a transform's (`aggregate`, `join`, ...),
        which mints its own `ops_` frame identity (`analysis_mcp.runner.pipeline`),
        distinct from the `spec_` one `_remember_manifest` wrote each
        retrieval's manifest under. Without this, `provenance.get` on the
        terminal frame's own key would find nothing. `evidence_frame_refs`
        names every retrieval the terminal frame rests on, in workflow order;
        the lineage written under `frame_ref` holds them all
        (`ProvenanceStore.alias`), beside `stat_var_count`, the distinct
        StatVars the terminal step declared its frame carries (`None` for a
        retrieval whose `get_data` call did not read the frame), with
        `carried_frame_refs` the retrievals whose StatVars the frame carries.
        `summed_reads` names each
        retrieval in `carried_frame_refs`, by its frame pair, that reaches the
        frame only through an analysis call that added up its StatVars, with
        how many it added (`harness.graph.answer._carried_parts`), and counts
        it as that many. `warnings` are the warnings the terminal step's
        answer raised, held with the lineage so the frame's card states them
        whether or not its derived manifest reads back
        (`harness.studio.clients.executor.McpExecutor._assemble_component`).
        `source_names` names, by a retrieval's frame pair, the source node (`ref`) and
        `label` the plan's search answer gave it, kept on its lineage member
        (`ProvenanceInput.source_name`). Called once
        per terminal frame from
        `harness.graph.answer.link_evidence_to_terminal_frames`.

        A no-op when `provenance` was never given. All-or-nothing: when any
        retrieval's manifest was never recorded (its tool was not `get_data`,
        it ran through a different `RecordingSurface`, or the store evicted
        it), nothing is written, a warning names the frame, and the card for
        that frame stays withheld rather than citing fewer sources than it
        rests on.
        """
        if self._provenance is None:
            return
        linked = self._provenance.alias(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
            sources=[
                (ref.get("spec_id"), ref.get("content_version")) for ref in evidence_frame_refs
            ],
            stat_var_count=stat_var_count,
            carried=[
                (ref.get("spec_id"), ref.get("content_version")) for ref in carried_frame_refs
            ],
            summed_reads={
                (read["spec_id"], read["content_version"]): read["count"] for read in summed_reads
            },
            warnings=warnings,
            source_names={
                (named["spec_id"], named["content_version"]): SourceName(
                    ref=named["ref"], label=named["label"]
                )
                for named in source_names
            },
        )
        if not linked:
            logger.warning(
                "provenance: no lineage written for frame spec_id=%r content_version=%r; "
                "a retrieval frame it rests on has no recorded manifest (%s)",
                frame_ref.get("spec_id"),
                frame_ref.get("content_version"),
                ", ".join(str(ref.get("spec_id")) for ref in evidence_frame_refs) or "none named",
            )

    def retrieval_manifest(self, *, frame_ref: Mapping[str, str | None]) -> dict[str, Any] | None:
        """The `get_data` result recorded for the retrieval that minted
        `frame_ref`, or `None` when it was never recorded. Read by
        `harness.graph`'s `execute` node via `getattr`, like `link_evidence`.
        """
        if self._provenance is None:
            return None
        lineage = self._provenance.get(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        return lineage[0].manifest if lineage is not None else None

    def drain(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        """Take (only) this conversation's records, preserving order: every
        one, or those appended before its `upto`th (`_Records.take`)."""
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        """Start the conversation's segment `segment` (`_Records.open`)."""
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Drop this conversation's records and counts once its segment's
        stream owner has ended, and end the segment (`_Records.forget`)."""
        self._records.forget(conversation)

    def count(self, conversation: str) -> int:
        """How many records this conversation has had appended (`_Records`)."""
        return self._records.count(conversation)

    def set_step_labels(
        self,
        conversation: str,
        labels: Mapping[str, str] | None = None,
        card_steps: Mapping[str, str] | None = None,
    ) -> None:
        """Remember `conversation`'s latest approved plan's step labels.

        Called from `harness.studio.translate.pauses.pause_frames` when it builds the
        `plan.proposed` frame, and when `/interrupt` resumes a paused turn.
        `labels` are the plan's own label for each step, by step id, and
        `card_steps` the card step each workflow step runs for (`card_step`).
        """
        self._step_labels[conversation] = dict(labels or {})
        self._card_steps[conversation] = dict(card_steps or {})

    def step_labels(self, conversation: str) -> dict[str, str]:
        """`conversation`'s latest plan step labels by step id, or `{}`."""
        return self._step_labels.get(conversation, {})

    def card_step(self, conversation: str, step: str) -> str | None:
        """The step of `conversation`'s latest plan card that workflow step
        `step` runs for (`harness.cards.plan_card.steps.card_steps`), or None for a step the
        card shows in no row. A plan whose card steps were not kept names
        the steps it holds labels for, the card's own."""
        card_steps = self._card_steps.get(conversation)
        if card_steps:
            return card_steps.get(step)
        return step if step in self.step_labels(conversation) else None


def record_detail(record: ExecutorRecord) -> str | None:
    """A successful recorded call's result (`result_detail`)."""
    return result_detail(record.tool, record.result)


def refused_detail(record: ExecutorRecord) -> str:
    """A failed recorded call's line: a seed step's plain sentence, else the
    sentence for its refusal's code."""
    if record.tool == SEED_STEP_TOOL:
        return SEEDS_UNUSED if record.step_id == SEEDS_STEP_ID else SEED_UNUSED
    refusal = record.result.get("refusal")
    if record.tool == APPLY_CHOICE_STEP_TOOL and isinstance(refusal, Mapping):
        # The note a plan card's switch shows (`harness.graph.nodes.switch`).
        return str(refusal.get("message"))
    return failure_detail(refusal if isinstance(refusal, Mapping) else {})


def settled_detail(event: StepSettled) -> str | None:
    """A complete plan step's detail: what its last call's answer states
    (`result_detail`), then the counts of the years around the one it serves
    (`StepSettled.years_beside`), or `None` when its ending carries no answer."""
    if event.result is None or event.called is None:
        return None
    stated = result_detail(event.called, _surface_call_outcome(event.called, event.result))
    beside = event.years_beside
    return facts(stated, beside.removeprefix("years: ") if beside else None)


def failed_detail(event: StepSettled) -> str:
    """The sentence closing failed plan step `event.step_id`'s line: its own
    call's refusal when its ending carries one, else its ending's terms."""
    if event.result is not None and event.called is not None:
        refusal = _surface_call_outcome(event.called, event.result).get("refusal")
        if isinstance(refusal, Mapping):
            return failure_detail(refusal)
    return failure_detail(event.failure or {})


def record_label(record: ExecutorRecord, plan_labels: Mapping[str, str]) -> str:
    """A recorded call's Activity line: a card's kind and title for a write
    (its summary reads `line_chart: <title>`), else the plan's label for
    its step, else the label of the verb its arguments compute."""
    if record.tool == "write_component":
        kind, _, title = str(record.result.get("summary") or "").partition(": ")
        if title:
            return f"{kind.replace('_', ' ').capitalize()}: {title}"
    return step_label(step_verb(record.tool, record.args), plan_labels.get(record.step_id or ""))
