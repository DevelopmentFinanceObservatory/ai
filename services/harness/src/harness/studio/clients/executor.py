"""The `search` tool's Resolver and the workflow's Executor over the child MCP servers.

`McpResolver` wraps data-mcp `search`; `McpExecutor` routes plan steps to
data-mcp (`get_data`) and presentation-mcp (`describe_frame` /
`write_component` / `describe_component`), and publishes a run's derived
results with their replay recipes (`publish_result`, the completion gate's
`harness.pipeline.execution.completion.ResultPublisher`). The analysis verbs reach
analysis-mcp through the execute node's `ToolSurface`, which
`harness.agents.host.surface.build_studio_surface` builds; this module never sees them.

Calls: both call the child servers `harness.server.create_app` runs in
process (`InProcessCalls`), through the vouched executor and the call core
`harness.agents.host.surface.build_studio_surface`'s surface uses
(`harness.pipeline.surface.parent.call_child`): each call bounded by its tool's deadline
(`harness.agents.host.surface.studio_deadlines`: per-tool where
`harness.pipeline.surface.capabilities. call_timeouts()` pins one, else
`Settings.mcp_call_timeout_s`), named for the current conversation's caller and Studio turn
(`harness.pipeline.surface.context.current_caller_turn`), the turn's Langfuse session and
this module's own `_meta` supplied beside the call, progress to the caller's
callback, and a call past its deadline cancelled in the child and raised as
`_McpTimeoutError`. Nothing is held between calls. data-mcp and analysis-mcp
record the caller as a stored frame's `writer`, and forward caller and turn to
dfo-apis. presentation-mcp ignores both: a component id grants reads, and the
`write_token` a create returns grants revises
(`common.telemetry.mcp_middleware.WRITE_TOKEN_KEY`).

Context discipline: what these return into session state and node payloads
is digest-sized. The resolver maps the search answer down to its digest
(`harness.pipeline.answer_digest.answer_digest`); the full answer never leaves
this module. The executor
returns frame REFERENCES; rows stay in the materialisation store.

Refusal grammar: every service refusal arrives as an MCP tool error whose
structured content is `{code, retry_mode, message, fix, ...}`; a
presentation refusal's `_meta` also carries its detail, display text and
values as the assembler gave them (`presentation_refusal_outcome`).
`refusal_outcome` normalises both into the graph's
`{"outcome": "refusal", "refusal": {code, retry_mode, fix, advice, message, origin}}` so
the execute node branches on one grammar, plus the refusal's own
`retry_after_s` and `limit_name` when it names them.
`origin` says who declined: `"service"` for a refusal an MCP service
returned, `"harness"` for those this module builds itself
(`unknown_tool`, and `resolved_revision_unavailable`,
`provenance_unavailable` or `stored_card_unreadable` for a card it withholds
after the platform accepted the write).

Retries: `McpExecutor` retries a `retry_after_delay` refusal on the plan
executor's own policy (`harness.pipeline.execution.classify.delay_before_retry`): at most
`MAX_ATTEMPTS_PER_STEP` attempts, each wait drawn with jitter from the
refusal's `retry_after_s`. A full frame row budget refuses every call that
arrives while it is full, and the jitter keeps those calls from retrying
together. The attempts and waits together stay within the tool's own call
deadline (`CallDeadlines.call_timeout_s`, 180 s for `get_data`): a retry
whose wait would carry the call past it is not made, so a refusal that
arrives at once is retried and one that arrived near the deadline, such as
`get_data`'s unanswered mint, comes back as it is. A retry still running when
the deadline arrives is cut off, so the attempts and waits never outlast the
deadline: a read returns the refusal before it, and `write_component` raises
the timeout a first attempt's deadline raises, since the platform may have
stored the write. `write_component` is retried only after the row budget's
refusal, which is raised before any platform write; `get_data` and
`describe_frame` are reads or idempotent mints and are retried on any
`retry_after_delay`. Every other refusal, and every transport
failure, comes back from the first attempt.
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
from harness.cards.frames.derived import derived_recipe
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
from harness.cards.rolling.cards import (
    AdmittedWrite,
    CardWithheld,
    DrawnPeriods,
    RollingCards,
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
    card_withheld_words,
    complete_frame,
    derived_frame_warnings,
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
    """The periods the platform drew of the card `outcome` stored, which its title is
    held to once it is stored (`harness.cards.rolling.cards.RollingCards.written`); `None`
    for an outcome that stored no card."""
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


# The codes of a derived frame dfo-apis does not hold, or holds no rows of any more.
_UNHELD_DERIVED_CODES = frozenset({"snapshot_not_found", "snapshot_revoked", "artifact_expired"})


async def _runner_publication(frame: FrameRef) -> FramePublished | PublishFault:
    """`frame` as dfo-apis' analysis runner published it, with the recipe it
    stored beside it (`harness.cards.frames.derived.derived_recipe`), or why it holds
    none: no such frame (`replay_unavailable`), a frame stored without a recipe
    (`recipe_unbuildable`), and any other failed read under its own code,
    retryable when dfo-apis says so."""
    try:
        recipe = await derived_recipe(frame)
    except DerivedUnread as exc:
        if exc.code in _UNHELD_DERIVED_CODES:
            return _replay_unavailable(frame, f"dfo-apis holds no such frame ({exc.code})")
        return PublishFault(code=exc.code, reason=exc.detail, retryable=exc.retryable)
    if recipe is None:
        return PublishFault(
            code=HarnessCode.RECIPE_UNBUILDABLE.value,
            reason=f"dfo-apis stored {frame.spec_id}/{frame.content_version} without a recipe",
            retryable=False,
        )
    return FramePublished(replay_key=recipe["replay_key"])


def _refused_load(result: Any) -> str | None:
    """Why an early load's `get_data` was refused, as one word
    (`data_mcp.get_data.admission.background_outcome`: the refusal's code, `unspecified`
    when it states none), `unspecified` for an answer that is not a version result, and
    `None` for a version result."""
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
    """The outcome of a `get_data` that answered `manifest`, read as `retrieved`, whose
    frame dfo-apis serves under `ref`."""
    return {
        "outcome": "ok",
        "frame_refs": [dict(ref)],
        "store_refs": [retrieved.frame_ref.model_dump(mode="json")],
        "summary": retrieval_summary(manifest),
        "rows": retrieved.version.coverage.rows,
        "warnings": [dict(warning) for warning in retrieved.version.warnings],
    }


def _replay_unavailable(frame: FrameRef, why: str) -> PublishFault:
    return PublishFault(
        code=HarnessCode.REPLAY_UNAVAILABLE.value,
        reason=f"frame {frame.spec_id}/{frame.content_version} cannot be replayed: {why}",
        retryable=False,
    )


@dataclasses.dataclass(frozen=True)
class _Assembled:
    """A card `McpExecutor._assemble_component` built: the wire component,
    and the frame, lineage, stored StatVar count (`None` when the store
    holds none) and stored step warnings it was built from, which the card's
    write commits."""

    component: dict[str, Any]
    frame: tuple[str | None, str | None]
    lineage: Lineage
    stat_var_count: int | None
    warnings: tuple[Mapping[str, Any], ...] = ()


@dataclasses.dataclass(frozen=True)
class _Restore:
    """What `McpExecutor._restore_card_lineage` found before a write: the
    complete frame the write named, whether the write commits its card's
    lineage, and the frame the read ran for, when one ran for a frame."""

    named: tuple[str, str] | None
    carry: bool
    read: tuple[str, str] | None = None


class McpExecutor:
    """Plan steps against data-mcp and presentation-mcp, in the graph's outcome grammar.

    Writes every fetched manifest into `provenance` (
    `harness.cards.frames.provenance.ProvenanceStore`), keyed by frame reference, so a later
    `write_component` on that frame can assemble wire provenance without re-fetching. That
    store is shared with `harness.studio.translate.recording.RecordingSurface`, the
    approved-plan path's own writer, and `_assemble_component` below reads
    from it whichever path retrieved the frame.

    A `write_component` on a frame the store does not hold first puts back
    the lineage stored with the conversation's cards (`card_lineages`,
    `_restore_card_lineage`), so an edit on another instance or after a
    restart reads the card's frame as the instance that drew it did. A drawn
    card's outcome carries its frame's `harness.cards.frames.provenance.CardLineage` under
    `CARD_LINEAGE_KEY`, for the card's write to commit with it; the store
    keeps the first one a card commits. Restoring is best effort: a read that
    finds nothing or fails leaves the write as it would be with no lineage
    store.

    Every `write_component` passes `harness.cards.rolling.cards.RollingCards.admit`
    before it is sent (`harness.cards.rolling.cards.RollingCards.written`), whoever asked for
    it. A card whose period follows the latest data is written on the frame of the series it
    draws, replayed through `rolling_cards` when that is another frame than the
    one the intent names, and is refused with a harness refusal when its title
    names a year or no such frame can be had. A `describe_frame` view of a
    frame that rolls carries `rolling: true`, so whoever reads the view to
    title a card knows.

    `sleep` waits between retries, `jitter` draws each wait and `clock` times
    a call's attempts against its deadline (see the module docstring's
    "Retries" note); all three are injectable so tests neither wait, draw at
    random nor read the real clock.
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
        # `harness.server.create_app` builds one `ProvenanceStore` and passes
        # it here and to `RecordingSurface` alike; a caller with no plan
        # path to share it with (a test, `McpResolver`'s doubles) gets a
        # private one.
        self._provenance = provenance if provenance is not None else ProvenanceStore()
        # The lineages stored with the conversation's cards, read on a miss.
        self._card_lineages = card_lineages
        # Lineage reads that ran past their budget, cancelled and left to
        # finish their cleanup (`_read_card_lineage`), held so they are not
        # collected while they do.
        self._abandoned_reads: set[asyncio.Task[Any]] = set()
        # The rules for a card whose period follows the latest data, with the
        # frames and replays they have found, shared by every conversation. Cards
        # passed in are closed by the refresh that built them
        # (`harness.studio.refresh.LiveRefresh.rolling_cards`); cards built here
        # replay nothing.
        self._rolling_cards = (
            rolling_cards if rolling_cards is not None else RollingCards(replay=None, clock=clock)
        )
        self._data_calls = InProcessCalls("data-mcp", deadlines=self._deadlines)
        self._presentation_calls = InProcessCalls("presentation-mcp", deadlines=self._deadlines)

    async def publish_result(self, frame: FrameRef) -> FramePublished | PublishFault:
        """See that the derived `frame` is published to apis with its replay
        recipe: the completion gate's publisher
        (`harness.pipeline.execution.completion.ResultPublisher`).

        dfo-apis' analysis runner computed `frame` and stored it with its recipe,
        so its replay key is read back from dfo-apis (`_runner_publication`).
        """
        return await _runner_publication(frame)

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run one plan step; `on_progress` hears its MCP progress notifications
        and a report naming each retry before its wait starts.

        A `retry_after_delay` refusal that `safe_to_repeat` allows is retried
        while `harness.pipeline.execution.classify.delay_before_retry` names a wait and the time
        spent on this call's attempts so far, plus that wait, stays within the
        tool's call deadline. Each retry runs under the time left of that
        deadline, so the whole call never outlasts it. A read the deadline cuts
        short returns the refusal that preceded it. A `write_component` it cuts
        short raises `_McpTimeoutError`, as a first attempt's timeout does: the
        attempt was sent, so the platform may have stored the write, and the
        earlier refusal no longer says what happened. Any other outcome, and
        the refusal no retry follows, comes back as it is.
        """
        if tool == "write_component":
            hint = complete_frame({"frame_ref": args.get(CARD_FRAME_KEY)})
            args = {key: value for key, value in args.items() if key != CARD_FRAME_KEY}
            restored = await self._restore_card_lineage(args, hint=hint)
            named = restored.named

            async def send(admitted: AdmittedWrite) -> dict[str, Any]:
                self._share_provenance(admitted)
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
                    read_view=self._frame_view,
                    read_stored=self._stored_component,
                    send=send,
                    drawn=_drawn_periods,
                    log=logger,
                )
            except CardWithheld as withheld:
                return {"outcome": "refusal", "refusal": card_withheld_words(withheld)}
        # Claimed before `_retried` starts its clock, so a wait that gives no answer takes
        # nothing from the deadline and the retries of the call made after it.
        if (taken := await self._taken_early(tool, args)) is not None:
            return taken
        return await self._retried(tool, args, on_progress=on_progress, call=self._attempt)

    async def _taken_early(self, tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """The outcome of `tool` with `args` from the answer an early load holds for it
        (`harness.studio.clients.early_load.claim_early`), else `None`. A `get_data`
        answer is recorded as the call's own, and so is a cancel of the wait for one."""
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
        """One call of `tool` through `call` (`_attempt`, or `_write` for a
        `write_component`) and the retries `__call__` describes."""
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
            # The client's own timeout restarts on every request, so the
            # retry runs under what is left of the call's deadline.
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
                    # The budget's cancel passes through `_recorded_get_data`
                    # without reaching its own recording, so the attempt is
                    # recorded here, unless it already left an observation.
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
        """One `get_data` call with `args`, marked background, and the outcome as a
        word (`data_mcp.get_data.admission.background_outcome`): data-mcp's `"minted"`
        when dfo-apis stores the dataset's latest version, `"queued"` when a job builds
        it, or a refusal's code. data-mcp sends the version request with
        `Prefer: wait=0` and answers once dfo-apis has answered it
        (`data_mcp.get_data.version_path.request_in_background`).

        The mark rides the request `_meta` (`data_mcp.get_data.admission`). Sent
        once, without `_retried`, and nothing is written to the provenance store: the
        call only starts the build execution will read (`harness.pipeline.early_mint`).
        It adds one `dfo.tool_result` marked background, inside a `turn.early_mint` root
        on the turn's trace when it ends after the segment that offered it
        (`record_get_data`), and the turn hears no fetched spec from it. A failed call
        raises, as `InProcessCalls.call` does.
        """
        result = await self._recorded_get_data(args, admission=BACKGROUND_ADMISSION)
        return background_outcome(result.structured_content)

    async def early(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """One `get_data` or `describe_frame` of an early load
        (`harness.studio.clients.early_load`), its answer kept for the model's own call,
        in the outcome `__call__` gives. The executor an early fetch runs on.

        Sent once, without `_retried`. `get_data` is marked `BACKGROUND_LOAD`
        (`data_mcp.get_data.admission`), so it waits for no build: a version
        dfo-apis has yet to build is refused, which ends the load. Nothing is written to
        the provenance store and the turn hears no fetched spec: the model's own
        `get_data` does both, from the answer it claims. A call that does not succeed
        cancels the load (`EarlyLoads.keep`).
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
        """Put back the stored lineage a `write_component` reads when the store
        does not hold it, before the write is sent, so the rolling-card rules
        (`harness.cards.rolling.cards.RollingCards.written`) and the card's assembly
        (`_assemble_component`) read it from the store. Returns the frame the write named, when it
        names a complete `(spec_id, content_version)` pair, whether the write
        is to commit its card's lineage, and the frame a read ran for.

        A create names its frame in its intent, and a revise through `hint`,
        the frame a caller read from the card's stored intent. A named frame
        the store holds reads nothing. Otherwise one read
        (`_read_card_lineage`) finds the revised card's own lineage, else that
        of a card drawn from the named frame or whose write named it. A create
        on a bare `spec_` id reads nothing here; its frame is looked up once
        the platform has resolved it (`_drawn`).

        Restoring is best effort: a read that finds nothing or fails leaves the
        write to go on exactly as it would with no lineage store, and its card
        is withheld after the write when its frame has no lineage. A create
        always commits its lineage; a revise only when its read ran and found
        no row of the card's own.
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
        """Whether the store holds `frame`'s lineage in this conversation."""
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
        """`card_lineages`' stored lineage for conversation `key`, read in one
        attempt that the write waits for at most `LINEAGE_READ_BUDGET_S`. A
        read that fails, whatever the cause, is logged and reads as none
        stored. One that runs past the budget reads as none too: it runs as a
        task of its own, so a connection that stalls while the read is
        cancelled holds up only that task, which is left to finish its cleanup
        and logged if it fails (`harness.db.best_effort.bounded_read`)."""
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
        """The outcome of a `write_component` the platform stored, once
        `_retried` and its deadline are done with: the card assembled on the
        lineage the store holds for the frame the platform resolved it to
        (`resolved_frame`), or the refusal that withholds it.

        When the store lacks that frame (a bare `spec_` id the platform
        resolved, or a frame held under the pair the write named while its
        served pair was evicted), one read puts its stored lineage back first,
        unless `read`, the frame the read before the write ran for, is that
        frame. The write was sent, so a read that fails is logged and the card
        is judged on what the store holds."""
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
            # `RecordingExecutor.__call__` pops this into the conversation's
            # `write_tokens` before the outcome reaches any other reader.
            outcome[WRITE_TOKEN_KEY] = written.write_token
        # Taken off by `RecordingExecutor.__call__` too, for the card's write,
        # which commits the lineage the card was assembled from.
        outcome[CARD_LINEAGE_KEY] = CardLineage(
            component_id=str(component["component_id"]),
            frame=assembled.frame,
            lineage=assembled.lineage,
            stat_var_count=assembled.stat_var_count,
            warnings=assembled.warnings,
        )
        return outcome

    def _share_provenance(self, admitted: AdmittedWrite) -> None:
        """Give the frame a write was moved to, a replay of the frame the intent named
        for the card's own series, the lineage of that frame, because the replay
        computes the same recipe and so rests on the same retrievals and carries the
        same StatVars."""
        if admitted.replayed_from is None:
            return
        conversation = current_conversation_id.get()
        source = (
            admitted.replayed_from.get("spec_id"),
            admitted.replayed_from.get("content_version"),
        )
        target = admitted.args["intent"]["frame_ref"]
        self._provenance.alias(
            conversation=conversation,
            spec_id=target["spec_id"],
            content_version=target["content_version"],
            sources=[source],
            stat_var_count=self._provenance.stat_var_count(
                conversation=conversation, spec_id=source[0], content_version=source[1]
            ),
            warnings=self._provenance.warnings(
                conversation=conversation, spec_id=source[0], content_version=source[1]
            ),
        )

    async def _frame_view(self, frame_ref: Mapping[str, Any]) -> dict[str, Any] | None:
        """The view of `frame_ref`, or `None` when presentation-mcp refuses it."""
        described = await self._presentation("describe_frame", {"frame_ref": dict(frame_ref)})
        return described.get("view") if described.get("outcome") == "ok" else None

    async def _stored_component(self, component_id: str) -> dict[str, Any] | None:
        """`component_id`'s head revision as `describe_component` gives it, with
        the revision's resolved payload under `resolved_payload` when the read
        carried one, or `None` when presentation-mcp refuses the read."""
        described = await self._presentation("describe_component", {"component_id": component_id})
        body = described.get("component_body")
        if described.get("outcome") != "ok" or not isinstance(body, dict):
            return None
        return {**body, "resolved_payload": described.get("resolved_payload")}

    async def _attempt(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None
    ) -> dict[str, Any]:
        """One call of `tool`, in the outcome grammar."""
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
        """One `get_data` call on data-mcp, which adds one `dfo.tool_result`
        observation however it ends: its result,
        `timeout`, `cancelled`, or `transport_failed`. A cancel by
        `_retried`'s budget is left for `_retried` to record as `timeout`.
        A call with a background `admission` is marked so (`McpExecutor.get_data_in_background`,
        `McpExecutor.early`)."""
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
        """A kinds read of one stored version (`VERSION_TYPES_TOOL`): the pair data-mcp
        registered the typed frame under, as both its frame and store ref."""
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
        """The outcome of a `get_data` with `args` that gave `answer`, its lineage stored
        and its spec noted as fetched."""
        manifest = dict(answer or {})
        try:
            retrieved = parse_retrieved(manifest)
        except RetrievedError as exc:
            return refusal_outcome(None, fallback_text=f"get_data answered {exc}")
        # The frame goes straight to describe_frame and charts, which read it from
        # apis under the pair `put_retrieval` returns. The materialisation
        # store holds it under the pair the result states as its `frame_ref`.
        ref = self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=requested_spec(args),
        )
        outcome = _retrieved_outcome(manifest, retrieved, ref=ref)
        # Only a built outcome counts as the attempt's result: a retry the
        # budget cancels before this tells the turn of no fetched spec.
        note_spec_use("fetched", retrieved.version.dataset.id)
        return outcome

    async def _described_frame(
        self, args: Mapping[str, Any], body: dict[str, Any]
    ) -> dict[str, Any]:
        """The outcome of the `describe_frame` call `args` whose view is `body`, marked
        `rolling` for a frame whose cards are replayed as data moves
        (`RollingCards.frame`). A frame whose recipe read failed in a way a retry may
        mend is refused `transient_unavailable`, since whether it rolls is not known.
        A frame whose rolling recipe `RollingCards.frame` refuses for good, one that
        carries no anchor, is refused as a card written on it would be."""
        frame_ref = args.get("frame_ref")
        try:
            rolling = isinstance(frame_ref, Mapping) and await self._rolling_cards.frame(frame_ref)
        except CardWithheld as withheld:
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
        """One call of presentation-mcp's `tool`: the result, its body, and the create's
        write token taken off the body. The body is a `describe_frame` view or a
        refusal's envelope from `structuredContent`, else the component's payload from
        `_meta` (`COMPONENT_REPLY_META_KEY`)."""
        if tool in {"write_component", "describe_component"}:
            # The event stream carries the render, and a component's result is
            # read from its `_meta` payload alone, so neither the text projection
            # nor the chart image presentation-mcp sends this undeclared client
            # would reach anybody.
            args = {**args, "include_projection": "none"}
        result = await self._presentation_calls.call(tool, args, on_progress=on_progress)
        # A describe_frame's view is its structured content; a component's payload rides
        # in `_meta`. A create's write token is a secret: taken off the result's own
        # payload here, before anything reads it, and handed on only beside the component.
        stated = None if tool == "describe_frame" or result.is_error else result.meta or {}
        payload = (
            result.structured_content if stated is None else stated.get(COMPONENT_REPLY_META_KEY)
        )
        write_token = payload.pop(WRITE_TOKEN_KEY, None) if isinstance(payload, dict) else None
        return result, dict(payload or {}), write_token

    async def _presentation(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """A `describe_frame` or `describe_component` call, in the outcome grammar."""
        result, body, _ = await self._presentation_call(tool, args, on_progress=on_progress)
        if result.is_error:
            return presentation_refusal_outcome(
                body, result.meta, fallback_text=result_text(result)
            )
        if tool == "describe_frame":
            return await self._described_frame(args, body)
        envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        # The body is the component's payload from `_meta`. The resolved payload
        # holds the labels the platform drew for the revision's relative periods.
        return {
            "outcome": "ok",
            "frame_refs": [],
            "component_body": body,
            "resolved_payload": envelope if isinstance(envelope, dict) else None,
        }

    async def _write(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any] | Written:
        """One `write_component` call: the refusal in the outcome grammar, or
        the stored write (`Written`) for `__call__` to assemble once
        `_retried` returns, so restoring the resolved frame's lineage and the
        assembly run outside the call's deadline."""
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
        """Build the wire `component.created` body from a `write_component`
        result, with the frame, lineage and stored StatVar count it was built
        from (`_Assembled`).

        `reply` is the component payload the result carries in
        `_meta[COMPONENT_REPLY_META_KEY]` (`component_id`, `revision`, the
        platform's fact summary) and `envelope` the resolved
        revision presentation-mcp carries beside it in
        `_meta[RESOLVED_PAYLOAD_META_KEY]`. The envelope becomes the wire
        `payload` verbatim and answers `type`, `catalog_version` and the
        frame reference (`provenance.inputs[0]`, the frame the stored intent
        names, which a revise patch does not carry). The wire fact summary is
        mapped from the platform's, and the wire provenance is assembled
        from the cached mint manifest(s) of that frame. The component's own
        `warnings`, where `reply` states any, ride as given. A card drawn from a
        derived (`ops_`) frame also states the warnings dfo-apis serves in
        that frame's manifest (`derived_frame_warnings`), then those the
        step that produced the frame raised (`ProvenanceStore.warnings`),
        after the retrievals' own and each code once, so a failed manifest
        read still states what the step raised. `period`, the period members
        the result carries in `_meta` (`Written.period`), rides under
        `STREAM_PERIOD_KEY`, which only the stream frames read.

        A frame resting on several retrievals (a join, a compare) has a
        lineage of several manifests (`harness.cards.frames.provenance.ProvenanceStore`),
        which `merged_manifest` folds into one before the wire shapes are
        built; `wire_provenance` also lists each retrieval as an input.

        `indicator_count` counts the StatVars of the frame the card draws
        from, which is the count the step that produced the frame declared
        (`ProvenanceStore.stat_var_count`), or, for a retrieval's frame, the
        StatVars its version result states (`retrieval_stat_var_count`).

        Returns `None`, refusing to assemble, when the frame has no lineage.
        It was never linked
        (`harness.graph.answer.link_evidence_to_terminal_frames`, which links
        nothing when a retrieval it rests on has no manifest), the store has
        evicted it, or the envelope names no input frame at all. A card
        built anyway would state a source it cannot support, which is worse
        than no card. `withheld_card` turns a `None` here into a
        `provenance_unavailable` refusal.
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
        frame_warnings = [*await derived_frame_warnings(frame_ref), *step_warnings]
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
            ),
        }
        if warnings := stated_warnings(reply.get("warnings")):
            component["warnings"] = warnings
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
