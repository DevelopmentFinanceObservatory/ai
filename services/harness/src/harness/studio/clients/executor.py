"""The workflow's Executor over the child MCP servers, which run in this process.

Every refusal has one grammar (`refusal_outcome`), whose `origin` is `"service"` for one an MCP
service returned and `"harness"` for one built here. Only a `retry_after_delay` refusal is retried,
with jitter, since calls refused by one full row budget would otherwise retry together.
`write_component` is retried only after the row budget's refusal, the one raised before any platform
write.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any

from analysis_mcp.runner.derived import DerivedUnread
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import (
    COMPONENT_REPLY_META_KEY,
    MINT_ADMISSION_META_KEY,
    PERIOD_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
)
from common.mcp.refusal import RetryMode as WireRetryMode
from common.mcp.warning_audience import stated_warnings
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from data_mcp.get_data.admission import (
    BACKGROUND_ADMISSION,
    BACKGROUND_LOAD,
    Admission,
    background_outcome,
)
from mcp.types import REQUEST_TIMEOUT, ErrorData
from presentation_mcp.assembler.contract import period_members

from harness.agents.host.surface import studio_deadlines
from harness.cards.charts.rows import VERSION_TYPES_TOOL
from harness.cards.frames.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    CardLineages,
    Lineage,
    ProvenanceStore,
    merged_manifest,
    retrieval_stat_var_count,
)
from harness.cards.frames.readers import derived_recipe
from harness.cards.rolling.cards import (
    AdmittedWrite,
    CardWithheld,
    DrawnPeriods,
    RollingCards,
    SavedFrameWithheld,
    axis_window,
    drawn_period_window,
    resolved_basis,
)
from harness.db.best_effort import bounded_read
from harness.pipeline.contracts import PRESENTATION_TOOLS, HarnessCode, harness_refusal
from harness.pipeline.execution.classify import MAX_ATTEMPTS_PER_STEP, Jitter, delay_before_retry
from harness.pipeline.execution.completion import FramePublished, PublishFault
from harness.pipeline.surface.context import current_conversation_id, current_conversation_key
from harness.pipeline.surface.retrieved import Retrieved, RetrievedError, parse_retrieved
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ProgressReport,
    deliver_progress,
    note_spec_use,
    record_tool_failure,
    record_tool_result,
)
from harness.settings import Settings
from harness.studio.clients.early_load import EARLY_LOAD_SPAN, claim_early, keep_early
from harness.studio.clients.resolver import (
    DESCRIBE_PENDING_MESSAGE,
    DESCRIBE_REFUSED_MESSAGE,
    EARLY_MINT_SPAN_NAME,
    LINEAGE_READ_BUDGET_S,
    InProcessCalls,
    _McpTimeoutError,
    attempt_budget,
    attempt_recorded,
    record_get_data,
)
from harness.studio.clients.summaries import (
    Written,
    calculated_frame,
    card_withheld_words,
    complete_frame,
    envelope_partial_period,
    envelope_title,
    presentation_refusal_outcome,
    refusal_of,
    refusal_outcome,
    requested_spec,
    resolved_frame,
    result_text,
    retrieval_summary,
    safe_to_repeat,
    served_spec_ids,
    wire_fact_summary,
    wire_provenance,
    withheld_card,
)
from harness.wire.frames import STREAM_PERIOD_KEY

logger = logging.getLogger(__name__)


def _drawn_periods(outcome: dict[str, Any]) -> DrawnPeriods | None:
    if outcome.get("outcome") != "ok":
        return None
    component = outcome["component"]
    drawn = (component.get("payload") or {}).get("component") or {}
    return DrawnPeriods(
        component_id=component.get("component_id"),
        title=(drawn.get("title") or {}).get("text"),
        window=drawn_period_window(drawn, (component.get("fact_summary") or {}).get("window")),
        basis=resolved_basis(component.get("payload")),
    )


async def _runner_publication(frame: FrameRef) -> FramePublished | PublishFault:
    """`frame` as dfo-apis published it, with its recipe, or why there is none. A failed read keeps
    its code.
    """
    try:
        recipe = await derived_recipe(frame)
    except DerivedUnread as exc:
        return PublishFault(code=exc.code, reason=exc.detail, retryable=exc.retryable)
    if recipe is None:
        return PublishFault(
            code=HarnessCode.RECIPE_UNBUILDABLE.value,
            reason=f"dfo-apis stored {frame.spec_id}/{frame.content_version} without a recipe",
            retryable=False,
        )
    return FramePublished(replay_key=recipe["replay_key"])


def _refused_load(result: Any) -> str | None:
    """Why an early load's `get_data` was refused, `None` for a version result."""
    if result.is_error:
        outcome = background_outcome(result.structured_content)
        return HarnessCode.UNSPECIFIED.value if outcome == "answered" else outcome
    try:
        parse_retrieved(result.structured_content or {})
    except RetrievedError:
        return HarnessCode.UNSPECIFIED.value
    return None


def _retrieved_outcome(
    manifest: Mapping[str, Any], retrieved: Retrieved, *, ref: Mapping[str, str | None]
) -> dict[str, Any]:
    return {
        "outcome": "ok",
        "frame_refs": [dict(ref)],
        "store_refs": [retrieved.frame_ref.model_dump(mode="json")],
        "summary": retrieval_summary(manifest),
        "rows": retrieved.version.coverage.rows,
        "warnings": [dict(warning) for warning in retrieved.version.warnings],
        **({"breakdown_note": note} if (note := retrieved.breakdown_note) is not None else {}),
    }


@dataclasses.dataclass(frozen=True)
class _Assembled:
    """A card with what it was built from, which its write commits."""

    component: dict[str, Any]
    frame: tuple[str | None, str | None]
    lineage: Lineage
    stat_var_count: int | None
    warnings: tuple[Mapping[str, Any], ...] = ()


@dataclasses.dataclass(frozen=True)
class _Restore:
    """What `_restore_card_lineage` found before a write: the frame named, whether the write commits
    its card's lineage, and the frame a read ran for.
    """

    named: tuple[str, str] | None
    carry: bool
    read: tuple[str, str] | None = None


class McpExecutor:
    """Plan steps against data-mcp and presentation-mcp.

    `provenance` must be the store `RecordingSurface` writes, since a card's assembly reads from it
    whichever path retrieved the frame. A frame it lacks gets back the lineage stored with the
    conversation's cards, so an edit on another instance or after a restart still has its sources.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        provenance: ProvenanceStore | None = None,
        card_lineages: CardLineages | None = None,
        rolling_cards: RollingCards | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Jitter = random.uniform,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sleep = sleep
        self._jitter = jitter
        self._clock = clock
        self._deadlines = studio_deadlines(settings=settings)
        # A caller with no plan path to share a store with gets a private one.
        self._provenance = provenance if provenance is not None else ProvenanceStore()
        self._card_lineages = card_lineages
        # Kept so cancelled reads are not collected while they finish their cleanup.
        self._abandoned_reads: set[asyncio.Task[Any]] = set()
        # Shared by every conversation. A caller that passes its instance closes it.
        self._rolling_cards = (
            rolling_cards if rolling_cards is not None else RollingCards(clock=clock)
        )
        self._data_calls = InProcessCalls("data-mcp", deadlines=self._deadlines)
        self._presentation_calls = InProcessCalls("presentation-mcp", deadlines=self._deadlines)

    async def publish_result(self, frame: FrameRef) -> FramePublished | PublishFault:
        """See that the derived `frame` is published to apis with its replay recipe."""
        return await _runner_publication(frame)

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run one plan step. `on_progress` also hears of each retry before its wait starts.

        A read the tool's call deadline cuts short returns the refusal that preceded it. A
        `write_component` it cuts short raises `_McpTimeoutError`, since the platform may have
        stored the write.
        """
        if tool == "write_component":
            hint = complete_frame({"frame_ref": args.get(CARD_FRAME_KEY)})
            args = {key: value for key, value in args.items() if key != CARD_FRAME_KEY}
            restored = await self._restore_card_lineage(args, hint=hint)
            named = restored.named

            async def send(admitted: AdmittedWrite) -> dict[str, Any]:
                sent = await self._retried(
                    tool, admitted.args, on_progress=on_progress, call=self._write
                )
                outcome = (
                    await self._drawn(sent, read=restored.read)
                    if isinstance(sent, Written)
                    else sent
                )
                card = outcome.pop(CARD_LINEAGE_KEY, None)
                if card is not None and restored.carry:
                    outcome[CARD_LINEAGE_KEY] = (
                        dataclasses.replace(card, requested=named)
                        if named is not None and named != card.frame
                        else card
                    )
                return outcome

            try:
                return await self._rolling_cards.written(
                    args,
                    read_stored=self._stored_component,
                    send=send,
                    drawn=_drawn_periods,
                    log=logger,
                )
            except CardWithheld as withheld:
                return {"outcome": "refusal", "refusal": card_withheld_words(withheld)}
        # Before `_retried` starts its clock, so a wait that gives no answer takes nothing from the
        # deadline of the call made after it.
        if (taken := await self._taken_early(tool, args)) is not None:
            return taken
        return await self._retried(tool, args, on_progress=on_progress, call=self._attempt)

    async def _taken_early(self, tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """The answer an early load kept for this call, recorded as this call's, else `None`."""
        if tool == "describe_frame":
            return await claim_early(tool, args)
        if tool != "get_data":
            return None
        try:
            result = await claim_early(tool, args)
        except asyncio.CancelledError:
            record_tool_failure(tool, outcome="cancelled")
            raise
        if result is None:
            return None
        record_tool_result(tool, is_error=False, structured_content=result.structured_content)
        return self._accepted(args, result.structured_content)

    async def _retried[T: Mapping[str, Any] | Written](
        self,
        tool: str,
        args: dict[str, Any],
        *,
        on_progress: ProgressCallback | None,
        call: Callable[..., Awaitable[T]],
    ) -> T:
        deadline_s = self._deadlines.call_timeout_s(tool)
        started = self._clock()
        outcome = await call(tool, args, on_progress=on_progress)
        for attempt in range(MAX_ATTEMPTS_PER_STEP - 1):
            refusal = refusal_of(outcome)
            if refusal is None or not safe_to_repeat(tool, refusal):
                return outcome
            delay_s = delay_before_retry(refusal, attempt, jitter=self._jitter)
            if delay_s is None or self._clock() - started + delay_s > deadline_s:
                return outcome
            logger.info(
                "%s refused %s (retry_after_delay); retrying in %.2fs, attempt %d of %d",
                tool,
                refusal.get("code"),
                delay_s,
                attempt + 2,
                MAX_ATTEMPTS_PER_STEP,
            )
            if on_progress is not None:
                deliver_progress(
                    on_progress,
                    ProgressReport(
                        progress=attempt + 2,
                        total=MAX_ATTEMPTS_PER_STEP,
                        message=(
                            f"Retrying in {delay_s:.3g}s "
                            f"(attempt {attempt + 2} of {MAX_ATTEMPTS_PER_STEP})"
                        ),
                    ),
                )
            await self._sleep(delay_s)
            # The client's timeout restarts on every request, so the retry runs under what is left
            # of the deadline.
            attempt_recorded.set(False)
            try:
                async with asyncio.timeout(deadline_s - (self._clock() - started)) as budget:
                    token = attempt_budget.set(budget)
                    try:
                        outcome = await call(tool, args, on_progress=on_progress)
                    finally:
                        attempt_budget.reset(token)
            except TimeoutError as exc:
                if not budget.expired():
                    raise
                if tool == "get_data" and not attempt_recorded.get():
                    # The budget's cancel passes through `_recorded_get_data` unrecorded, so the
                    # attempt is recorded here unless it left an observation.
                    record_tool_failure("get_data", outcome="timeout")
                if tool == "write_component":
                    raise _McpTimeoutError(
                        ErrorData(
                            code=REQUEST_TIMEOUT,
                            message=f"{tool} ran past its {deadline_s:g}s call deadline",
                        ),
                        tool=tool,
                        arguments=args,
                    ) from exc
                return outcome
        return outcome

    async def get_data_in_background(self, args: dict[str, Any]) -> str:
        """One background `get_data`, and its outcome as a word: `"minted"`, `"queued"` or a
        refusal's code. Sent once, and nothing is written to the provenance store, since the call
        only starts the build execution will read.
        """
        result = await self._recorded_get_data(args, admission=BACKGROUND_ADMISSION)
        return background_outcome(result.structured_content)

    async def early(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """One call of an early load, its answer kept for the model's call. Sent once, and
        `get_data` waits for no build. The provenance store and the turn hear nothing of it until
        the model's call claims the answer.
        """
        if tool != "get_data":
            return await keep_early(
                tool,
                args,
                lambda: self._presentation(tool, args, on_progress=on_progress),
                refused=lambda outcome: (
                    str(refusal.get("code") or HarnessCode.UNSPECIFIED.value)
                    if (refusal := refusal_of(outcome)) is not None
                    else None
                ),
            )
        result = await keep_early(
            tool,
            args,
            lambda: self._recorded_get_data(
                args, on_progress=on_progress, admission=BACKGROUND_LOAD
            ),
            refused=_refused_load,
        )
        manifest = dict(result.structured_content or {})
        retrieved = parse_retrieved(manifest)
        return _retrieved_outcome(manifest, retrieved, ref=retrieved.version_ref.model_dump())

    async def _restore_card_lineage(
        self, args: Mapping[str, Any], *, hint: tuple[str, str] | None
    ) -> _Restore:
        """Put back the stored lineage a `write_component` reads when the store lacks it, before the
        write, since the rolling-card rules and the card's assembly read it.

        A read that finds nothing or fails leaves the write to go on, and its card is withheld
        afterwards when its frame has no lineage. A create always commits its lineage, a revise only
        when its read ran and found no row for the card.
        """
        component_id = args.get("component_id")
        revise = isinstance(component_id, str) and bool(component_id)
        named = hint if revise else complete_frame(args.get("intent"))
        key = current_conversation_key.get()
        if self._card_lineages is None or key is None:
            return _Restore(named=named, carry=not revise)
        if named is not None and self._holds(named):
            return _Restore(named=named, carry=not revise)
        if not revise and named is None:
            return _Restore(named=None, carry=True)
        card = await self._read_card_lineage(
            key, component_id=component_id if revise else None, frame=named
        )
        if card is not None:
            self._provenance.restore(conversation=current_conversation_id.get(), card=card)
        own_row = revise and card is not None and card.component_id == component_id
        return _Restore(named=named, carry=not own_row, read=named)

    def _holds(self, frame: tuple[str | None, str | None]) -> bool:
        return (
            self._provenance.get(
                conversation=current_conversation_id.get(),
                spec_id=frame[0],
                content_version=frame[1],
            )
            is not None
        )

    async def _read_card_lineage(
        self,
        key: tuple[str, str],
        *,
        component_id: str | None = None,
        frame: tuple[str | None, str | None] | None = None,
    ) -> CardLineage | None:
        """The stored lineage for conversation `key`. It runs as a separate task, so a connection
        that stalls while the read is cancelled holds up only that task.
        """
        assert self._card_lineages is not None
        return await bounded_read(
            self._card_lineages.card_lineage(*key, component_id=component_id, frame=frame),
            budget_s=LINEAGE_READ_BUDGET_S,
            held=self._abandoned_reads,
            logger=logger,
            what=lambda: (
                "write_component goes on without a stored lineage: reading the card "
                f"lineage of component_id={component_id!r} frame={frame!r}"
            ),
        )

    async def _drawn(self, written: Written, *, read: tuple[str, str] | None) -> dict[str, Any]:
        """The card of a `write_component` the platform stored, or the refusal that withholds it,
        outside the call's deadline.

        Stored lineage is read back first when the store lacks the frame the platform resolved,
        unless `read` is that frame. The write was sent, so a failed read only leaves the card
        judged on what the store has.
        """
        envelope = written.envelope
        frame = resolved_frame(envelope)
        key = current_conversation_key.get()
        if (
            self._card_lineages is not None
            and key is not None
            and frame is not None
            and frame != read
            and not self._holds(frame)
        ):
            card = await self._read_card_lineage(key, frame=frame)
            if card is not None:
                self._provenance.restore(conversation=current_conversation_id.get(), card=card)
        assembled = await self._assemble_component(
            reply=written.body, envelope=envelope, period=written.period
        )
        component = assembled.component if assembled is not None else None
        if (withheld := withheld_card(component, written.args)) is not None:
            return withheld
        assert assembled is not None and component is not None
        for spec_id in served_spec_ids(assembled.lineage):
            note_spec_use("drawn", spec_id)
        title = (written.args.get("intent") or {}).get("title") or envelope_title(envelope)
        summary = f"{component['type']}: {title}" if title else None
        outcome = {"outcome": "ok", "frame_refs": [], "component": component, "summary": summary}
        if isinstance(written.write_token, str) and written.write_token:
            # `RecordingExecutor.__call__` must pop this before any other reader gets the outcome.
            outcome[WRITE_TOKEN_KEY] = written.write_token
        # Taken off by `RecordingExecutor.__call__` too, for the card's write to commit.
        outcome[CARD_LINEAGE_KEY] = CardLineage(
            component_id=str(component["component_id"]),
            frame=assembled.frame,
            lineage=assembled.lineage,
            stat_var_count=assembled.stat_var_count,
            warnings=assembled.warnings,
        )
        return outcome

    async def _stored_component(self, component_id: str) -> dict[str, Any] | None:
        """The head revision of `component_id`, or `None` when presentation-mcp refuses the read."""
        described = await self._presentation("describe_component", {"component_id": component_id})
        body = described.get("component_body")
        if described.get("outcome") != "ok" or not isinstance(body, dict):
            return None
        return {**body, "resolved_payload": described.get("resolved_payload")}

    async def _attempt(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None
    ) -> dict[str, Any]:
        if tool == "get_data":
            return await self._get_data(args, on_progress=on_progress)
        if tool == VERSION_TYPES_TOOL:
            return await self._version_types(args, on_progress=on_progress)
        if tool in PRESENTATION_TOOLS and tool != "write_component":
            return await self._presentation(tool, args, on_progress=on_progress)
        return {
            "outcome": "refusal",
            "refusal": harness_refusal(
                code=HarnessCode.UNKNOWN_TOOL,
                message=f"the plan named a tool this executor does not route: {tool!r}",
            ),
        }

    async def _recorded_get_data(
        self,
        args: dict[str, Any],
        *,
        on_progress: ProgressCallback | None = None,
        admission: Admission = None,
    ) -> Any:
        """One `dfo.tool_result` observation however the call ends, except a cancel by `_retried`'s
        budget, which `_retried` records as `timeout`.
        """
        background = admission is not None
        meta = {MINT_ADMISSION_META_KEY: admission} if background else None
        root = EARLY_LOAD_SPAN if admission == BACKGROUND_LOAD else EARLY_MINT_SPAN_NAME
        try:
            result = await self._data_calls.call(
                "get_data", args, on_progress=on_progress, meta=meta
            )
        except _McpTimeoutError:
            record_get_data(
                partial(record_tool_failure, "get_data", outcome="timeout"),
                background=background,
                root=root,
            )
            attempt_recorded.set(True)
            raise
        except asyncio.CancelledError:
            budget = attempt_budget.get()
            if budget is None or not budget.expired():
                record_get_data(
                    partial(record_tool_failure, "get_data", outcome="cancelled"),
                    background=background,
                    root=root,
                )
                attempt_recorded.set(True)
            raise
        except Exception:
            record_get_data(
                partial(record_tool_failure, "get_data", outcome="transport_failed"),
                background=background,
                root=root,
            )
            attempt_recorded.set(True)
            raise
        record_get_data(
            partial(
                record_tool_result,
                "get_data",
                is_error=result.is_error,
                structured_content=result.structured_content,
            ),
            background=background,
            root=root,
        )
        attempt_recorded.set(True)
        return result

    async def _version_types(
        self, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        result = await self._data_calls.call(VERSION_TYPES_TOOL, args, on_progress=on_progress)
        if result.is_error:
            return refusal_outcome(result.structured_content, fallback_text=result_text(result))
        pair = (result.structured_content or {}).get("frame_ref")
        if not isinstance(pair, Mapping):
            return refusal_outcome(None, fallback_text=f"{VERSION_TYPES_TOOL} named no frame")
        return {"outcome": "ok", "frame_refs": [dict(pair)], "store_refs": [dict(pair)]}

    async def _get_data(
        self, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        result = await self._recorded_get_data(args, on_progress=on_progress)
        if result.is_error:
            return refusal_outcome(result.structured_content, fallback_text=result_text(result))
        return self._accepted(args, result.structured_content)

    def _accepted(self, args: dict[str, Any], answer: Mapping[str, Any] | None) -> dict[str, Any]:
        manifest = dict(answer or {})
        try:
            retrieved = parse_retrieved(manifest)
        except RetrievedError as exc:
            return refusal_outcome(None, fallback_text=f"get_data answered {exc}")
        # `describe_frame` and charts read the frame under this pair. The materialisation store has
        # it under the result's `frame_ref`.
        ref = self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=requested_spec(args),
        )
        outcome = _retrieved_outcome(manifest, retrieved, ref=ref)
        # Only a built outcome counts.
        note_spec_use("fetched", retrieved.version.dataset.id)
        return outcome

    async def _described_frame(
        self, args: Mapping[str, Any], body: dict[str, Any]
    ) -> dict[str, Any]:
        """A `describe_frame`'s outcome, marked `rolling` for a frame whose cards are replayed as
        data moves. A recipe read that may be retried refuses `transient_unavailable`, since
        whether the frame rolls is not known.
        """
        frame_ref = args.get("frame_ref")
        try:
            rolling = isinstance(frame_ref, Mapping) and await self._rolling_cards.frame(frame_ref)
        except CardWithheld as withheld:
            if isinstance(withheld, SavedFrameWithheld):
                return {"outcome": "refusal", "refusal": withheld.refusal}
            if withheld.refusal["code"] != HarnessCode.ROLLING_REPLAY_PENDING:
                refusal = harness_refusal(
                    code=HarnessCode.ROLLING_REPLAY_REFUSED, message=DESCRIBE_REFUSED_MESSAGE
                )
                return {"outcome": "refusal", "refusal": refusal}
            refusal = harness_refusal(
                code=HarnessCode.TRANSIENT_UNAVAILABLE,
                message=DESCRIBE_PENDING_MESSAGE,
                retry_mode=WireRetryMode.RETRY_AFTER_DELAY,
            )
            return {"outcome": "refusal", "refusal": refusal}
        view = {**body, "rolling": True} if rolling else body
        return {"outcome": "ok", "frame_refs": [], "view": view}

    async def _presentation_call(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None
    ) -> tuple[Any, dict[str, Any], Any]:
        """The result of one call, its body, and the create's write token taken off the body."""
        if tool in {"write_component", "describe_component"}:
            # A component's result is read from `_meta` alone, so nobody would read the text
            # projection or image.
            args = {**args, "include_projection": "none"}
        result = await self._presentation_calls.call(tool, args, on_progress=on_progress)
        # A create's write token is a secret, so it is taken off the payload before anything reads
        # it.
        stated = None if tool == "describe_frame" or result.is_error else result.meta or {}
        payload = (
            result.structured_content if stated is None else stated.get(COMPONENT_REPLY_META_KEY)
        )
        write_token = payload.pop(WRITE_TOKEN_KEY, None) if isinstance(payload, dict) else None
        return result, dict(payload or {}), write_token

    async def _presentation(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        result, body, _ = await self._presentation_call(tool, args, on_progress=on_progress)
        if result.is_error:
            return presentation_refusal_outcome(
                body, result.meta, fallback_text=result_text(result)
            )
        if tool == "describe_frame":
            return await self._described_frame(args, body)
        envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        # The resolved payload has the labels the platform drew for the revision's relative periods.
        return {
            "outcome": "ok",
            "frame_refs": [],
            "component_body": body,
            "resolved_payload": envelope if isinstance(envelope, dict) else None,
        }

    async def _write(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any] | Written:
        """The refusal, or the stored write, assembled by `__call__` outside the call's deadline."""
        result, body, write_token = await self._presentation_call(
            tool, args, on_progress=on_progress
        )
        if result.is_error:
            return presentation_refusal_outcome(
                body, result.meta, fallback_text=result_text(result)
            )
        envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        if not isinstance(envelope, dict) or not isinstance(envelope.get("component"), dict):
            logger.warning(
                "write_component withheld for component_id=%r: the result carries no "
                "resolved revision under _meta[%r]",
                body.get("component_id"),
                RESOLVED_PAYLOAD_META_KEY,
            )
            return {
                "outcome": "refusal",
                "refusal": harness_refusal(
                    code=HarnessCode.RESOLVED_REVISION_UNAVAILABLE,
                    message=(
                        "the platform stored the card but returned no resolved revision; "
                        "withholding the card rather than sending one with nothing to draw"
                    ),
                ),
            }
        period = (result.meta or {}).get(PERIOD_META_KEY)
        return Written(
            body=body,
            envelope=envelope,
            write_token=write_token,
            args=args,
            period=period_members(period) if isinstance(period, dict) else {},
        )

    async def _assemble_component(
        self,
        *,
        reply: dict[str, Any],
        envelope: dict[str, Any],
        period: Mapping[str, Any] | None = None,
    ) -> _Assembled | None:
        """Build the wire component from a `write_component` result.

        The frame is read from the envelope, since a revise patch names none. A derived frame's card
        also states the warnings its step raised, so a failed manifest read still states those.

        Returns `None` when the frame has no lineage or the envelope names no input frame. A card
        built anyway would state a source it cannot support.
        """
        component_id = reply["component_id"]
        revision = int(reply["revision"])
        catalog_version = str(envelope.get("catalog_version") or "unversioned")
        platform_facts = reply.get("fact_summary") or {}
        inputs = (envelope.get("provenance") or {}).get("inputs") or []
        frame_ref = inputs[0] if inputs else {}
        lineage = self._provenance.get(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        frame_stat_var_count = self._provenance.stat_var_count(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        if lineage is None:
            logger.warning(
                "write_component withheld for component_id=%r: no provenance is linked to "
                "frame spec_id=%r content_version=%r -- the card would have stated a source "
                "it cannot support",
                component_id,
                frame_ref.get("spec_id"),
                frame_ref.get("content_version"),
            )
            return None
        manifest = merged_manifest(lineage)
        step_warnings = self._provenance.warnings(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        raised = {warning.get("code") for warning in step_warnings}
        calculated = await calculated_frame(frame_ref)
        frame_warnings = [
            *(warning for warning in calculated.warnings if warning.get("code") not in raised),
            *step_warnings,
        ]
        component = {
            "component_id": component_id,
            "revision": revision,
            "type": str(envelope["component"].get("type", "")),
            "catalog_version": catalog_version,
            "min_catalog_version": catalog_version,
            "payload": envelope,
            "fact_summary": wire_fact_summary(
                platform_facts,
                component=envelope["component"],
                component_id=component_id,
                revision=revision,
                manifest=manifest,
                indicator_count=(
                    frame_stat_var_count
                    if frame_stat_var_count is not None
                    else retrieval_stat_var_count(lineage) or 0
                ),
            ),
            "provenance": wire_provenance(
                frame_ref=frame_ref,
                lineage=lineage,
                manifest=manifest,
                platform_facts=platform_facts,
                partial_period=envelope_partial_period(envelope),
                drawn=platform_facts.get("window") or axis_window(envelope["component"]),
                frame_warnings=frame_warnings,
                data_date=calculated.data_date,
            ),
        }
        if warnings := stated_warnings(reply.get("warnings")):
            component["warnings"] = warnings
        if isinstance(description := reply.get("description"), dict):
            component["description"] = description
        if period:
            component[STREAM_PERIOD_KEY] = dict(period)
        return _Assembled(
            component=component,
            frame=(frame_ref.get("spec_id"), frame_ref.get("content_version")),
            lineage=lineage,
            stat_var_count=frame_stat_var_count,
            warnings=step_warnings,
        )


__all__ = ["McpExecutor"]
