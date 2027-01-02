"""The per-segment records of tool calls and their Activity details."""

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
    result_detail,
    step_label,
    with_counts,
)
from harness.studio.translate.fatal import failure_detail
from harness.tools.charts import current_chart_entry
from harness.turn.conversation.store.store import StudioStore
from harness.turn.executor import Executor
from harness.turn.slots.frames import PlanStepRef
from harness.wire.base import ErrorCode

logger = logging.getLogger(__name__)


# For a stream that ends with its turn left as stored.
SEGMENT_LOST_DETAIL = failure_sentence(ErrorCode.TRANSIENT_UNAVAILABLE, RetryMode.RETRY_AFTER_DELAY)


# The write token is a grant the platform issued, and the card's frame a hint the executor strips.
_UNRECORDED_ARGS = frozenset({WRITE_TOKEN_KEY, CARD_FRAME_KEY})


@dataclass
class ExecutorRecord:
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    duration_ms: int
    # Captured at call time. Turns of different conversations share the wrapper, so the tag keeps
    # one translator from draining another's records.
    conversation: str
    # Read at call time, `None` for a call outside a plan.
    step_id: str | None = None
    # Stamped by `land_component`. The landing happens later, when the records are drained.
    land: bool = False
    # Taken off the result before anyone reads it, for the stream's owner to keep with the card.
    write_token: str | None = None
    # Taken off the result too, for the card's write to commit with the card.
    card_lineage: CardLineage | None = None
    # The `make_charts` call and chart entry a write drew, `None` outside one.
    chart_entry: tuple[str, int] | None = None
    # `None` for a frame registered outside a plan's hand-back or one two steps gave.
    plan_step: PlanStepRef | None = None
    # The `spec_id` the model fetched the card's frame by, `None` for a frame no `fetch` registered.
    part: str | None = None
    # Set on a refused write that was sent once more as another card, whose record stands for it.
    superseded: bool = False


current_segment: ContextVar[object | None] = ContextVar("studio_segment", default=None)
# Skips the segment check, for a caller that writes synchronously inside its turn's segment.
_IN_SEGMENT = object()


class _Records:
    """Records by conversation, in the order their calls finished. The segment's stream owner alone
    drains them.

    `count` must not start afresh while the owner runs, since a queued event has a count from before
    any drain and a reused one would hand it a later record. A call under a token that is not the
    running segment's is dropped, so it reaches no other segment's drain.
    """

    def __init__(self) -> None:
        self.items: list[ExecutorRecord] = []
        self._appended: dict[str, int] = {}
        self._taken: dict[str, int] = {}
        self._segments: dict[str, object] = {}

    def open(self, conversation: str, segment: object) -> None:
        self._segments[conversation] = segment

    def running(self, conversation: str) -> object | None:
        return self._segments.get(conversation)

    def append(self, record: ExecutorRecord, *, segment: object = _IN_SEGMENT) -> None:
        """Drops `record` when `segment` is not the conversation's running one."""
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
        self.items = [record for record in self.items if record.conversation != conversation]
        self._appended.pop(conversation, None)
        self._taken.pop(conversation, None)
        self._segments.pop(conversation, None)

    def take(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        """Every record, or the ones appended before the `upto`th."""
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
    """The refusal for a call that raised, `cancelled` for one stopped mid-flight."""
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
    """Wraps the injected executor so every call becomes wire progress, since the graph's nodes
    report no call as an event. Each record is tagged with its conversation, since concurrent
    turns share the wrapper.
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
        """Stamp `land` on the recorded write whose result has this exact `component` object. Call
        it right after `write_component` returns, with no `await` in between.
        """
        if (record := self._record_for(component)) is not None:
            record.land = True
            record.plan_step = plan_step
            record.part = part

    def supersede_write(self, result: dict[str, Any]) -> None:
        """Stamp `superseded` on the record of this exact refused `result`, so the retry's record
        alone stands for the card. Call it with no `await` after the refused write returns.
        """
        for record in reversed(self._records.items):
            if record.result is result:
                record.superseded = True
                return

    def _record_for(self, component: dict[str, Any]) -> ExecutorRecord | None:
        """By identity, the latest match."""
        for record in reversed(self._records.items):
            if record.result.get("component") is component:
                return record
        return None

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Catches `BaseException`, so a call cancelled mid-flight closes its step too."""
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
        """Record a step done without the executor. The `seed` node probes for this with `getattr`."""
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
        """Dropped when the call began in a `segment` that has ended since."""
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
        """Move a create's write token, the grant an edit needs, off `result` before anything else
        can read it. A `/v2` component has none. Any other create without one is logged as an
        error, since the next edit rebuilds that card as a new one.
        """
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
        """By the identity of `component`, without taking the record."""
        record = self._record_for(component)
        return record.write_token if record is not None else None

    def card_lineage(self, component: dict[str, Any]) -> CardLineage | None:
        """By the identity of `component`."""
        record = self._record_for(component)
        return record.card_lineage if record is not None else None

    def count(self, conversation: str) -> int:
        return self._records.count(conversation)

    def drain(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Call it once the segment's stream owner has ended."""
        self._records.forget(conversation)


def _surface_call_outcome(tool: str, result: ToolCallResult) -> dict[str, Any]:
    """A `ToolCallResult` in the outcome grammar. The digest is written for the model and names
    dcids, so it is never the summary, and is the `message` only of a refusal with no structured
    body, as an argument-validation error is.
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
    """Wraps a `ToolSurface` so every call outside a plan step becomes a frame. The executor's
    ending of a plan step states its line. A `get_data` step's manifest is written into
    `provenance`, so a card on its frame is not withheld for want of one.
    """

    def __init__(self, surface: ToolSurface, *, provenance: ProvenanceStore | None = None) -> None:
        self._surface = surface
        self._provenance = provenance
        self._records = _Records()
        # The latest approved plan's label for each step, by conversation.
        self._step_labels: dict[str, dict[str, str]] = {}
        # The plan card's step each workflow step runs for, by conversation.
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
            # There is no result to read, but the attempt still shows as a failed line.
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
        """Dropped when the call began in a `segment` that has ended since."""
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
        """It goes through `put_retrieval`, as the executor's does, so both writers agree on where a
        manifest is.
        """
        assert self._provenance is not None  # guarded by the caller
        self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=requested_spec_id if isinstance(requested_spec_id, str) else None,
        )

    async def restore_retrievals(self, results: Sequence[Mapping[str, Any]]) -> None:
        """Write stored `get_data` results into `provenance`, so the frames of a resumed run have
        the lineage of one that never left its turn.
        """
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
        """Write `frame_ref`'s lineage from the retrievals in `evidence_frame_refs`, since a
        transform mints an `ops_` frame with no manifest.

        `carried_frame_refs` are the retrievals whose `StatVar`s the frame has, and `summed_reads`
        those it only added up. `warnings` are kept with the lineage, so the card states them even
        when the derived manifest does not read back. When any retrieval's manifest is missing,
        nothing is written and the card stays withheld rather than citing fewer sources than it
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
        """`None` when it was never recorded. The `execute` node probes for this with `getattr`."""
        if self._provenance is None:
            return None
        lineage = self._provenance.get(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        return lineage[0].manifest if lineage is not None else None

    def drain(self, conversation: str, upto: int | None = None) -> list[ExecutorRecord]:
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Call it once the segment's stream owner has ended."""
        self._records.forget(conversation)

    def count(self, conversation: str) -> int:
        return self._records.count(conversation)

    def set_step_labels(
        self,
        conversation: str,
        labels: Mapping[str, str] | None = None,
        card_steps: Mapping[str, str] | None = None,
    ) -> None:
        self._step_labels[conversation] = dict(labels or {})
        self._card_steps[conversation] = dict(card_steps or {})

    def step_labels(self, conversation: str) -> dict[str, str]:
        return self._step_labels.get(conversation, {})

    def card_step(self, conversation: str, step: str) -> str | None:
        """`None` for a step the card shows in no row. A plan whose card steps were not kept names
        the steps it has labels for.
        """
        card_steps = self._card_steps.get(conversation)
        if card_steps:
            return card_steps.get(step)
        return step if step in self.step_labels(conversation) else None


def record_detail(record: ExecutorRecord) -> str | None:
    return result_detail(record.tool, record.result)


def refused_detail(record: ExecutorRecord) -> str:
    """A seed step's plain sentence, else the sentence for the refusal's code."""
    if record.tool == SEED_STEP_TOOL:
        return SEEDS_UNUSED if record.step_id == SEEDS_STEP_ID else SEED_UNUSED
    refusal = record.result.get("refusal")
    if record.tool == APPLY_CHOICE_STEP_TOOL and isinstance(refusal, Mapping):
        # The note a plan card's switch shows.
        return str(refusal.get("message"))
    return failure_detail(refusal if isinstance(refusal, Mapping) else {})


def settled_detail(event: StepSettled) -> str | None:
    if event.result is None or event.called is None:
        return None
    stated = result_detail(event.called, _surface_call_outcome(event.called, event.result))
    return with_counts(stated, [event.years_beside])


def failed_detail(event: StepSettled) -> str:
    """The step's call's refusal when its ending has one, else its ending's terms."""
    if event.result is not None and event.called is not None:
        refusal = _surface_call_outcome(event.called, event.result).get("refusal")
        if isinstance(refusal, Mapping):
            return failure_detail(refusal)
    return failure_detail(event.failure or {})


def record_label(record: ExecutorRecord, plan_labels: Mapping[str, str]) -> str:
    if record.tool == "write_component":
        kind, _, title = str(record.result.get("summary") or "").partition(": ")
        if title:
            return f"{kind.replace('_', ' ').capitalize()}: {title}"
    return step_label(step_verb(record.tool, record.args), plan_labels.get(record.step_id or ""))
