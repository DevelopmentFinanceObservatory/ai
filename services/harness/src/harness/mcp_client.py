"""The `search` tool's Resolver and the workflow's Executor over the loopback MCP mounts.

`McpResolver` wraps data-mcp `search`; `McpExecutor` routes plan steps to
data-mcp (`get_data`) and presentation-mcp (`describe_frame` /
`write_component` / `describe_component`), and publishes a run's derived
results with their replay recipes (`publish_result`, the completion gate's
`executor.completion.ResultPublisher`). The analysis verbs reach
analysis-mcp through the execute node's `ToolSurface` (see
`harness.agents.build_tool_surface`); this module never sees them. Both
speak MCP over streamable HTTP to the mounts `harness.server.create_app`
hosts in-process -- the same interface a split-out deployment would use, just
loopback.
Every `Client(...)` construction below goes through `self._policy`
(`harness.mcp_deadlines.McpTimeoutPolicy`), which carries `auth=self._token`
-- the same bearer `common.auth.bearer_token()` resolved when `create_app`
gated the mounts (`None` when the gate is disabled); the harness is the
mounts' one caller, so one token threaded through every call site is enough
-- and binds a finite call deadline (per-tool where `compiler.capabilities.
call_timeouts()` pins one, else `Settings.mcp_call_timeout_s`) and a finite
init deadline (`Settings.mcp_init_timeout_s`). FastMCP's own `Client`
defaults both to `None`, unbounded; on this, the harness's own served
request path, an unbounded MCP call holds the request open indefinitely.

Context discipline: what these return into session state and node payloads
is digest-sized. The resolver maps the search envelope down to its digest
(`harness.tool_contracts.resolver_digest`); the full envelope, with its
dozens of unbound definition slots, never leaves this module. The executor
returns frame REFERENCES; rows stay in the materialisation store.

Clients: every mount gets one client per conversation turn, held in a
`compiler.caller_clients.CallerClients` registry keyed by the conversation's
caller and the Studio turn (`harness.conversation.current_caller_turn`). The
client names that caller in its `x-dfo-caller` header and the turn in its
`x-dfo-turn` header on every request, since under the 2026-07-28 protocol
revision the MCP transport session lasts one request and cannot identify a
conversation. data-mcp and analysis-mcp record the caller as a stored frame's
`writer`, and forward caller and turn to dfo-apis. presentation-mcp ignores
both: a component id grants reads, and the `write_token` a create returns
grants revises (`common.mcp_telemetry.WRITE_TOKEN_KEY`).

Holding a client for a whole turn means a client that breaks mid-turn would
otherwise keep failing every later call of the turn the same way,
with nothing to reconnect it. `_call_held` is where every call site draws
the line: a read timeout says only that one call ran past its own deadline, not that the
client is broken, so the client stays cached; anything else discards it, so
the next call reconnects instead of repeating the same failure.

Refusal grammar: every service refusal arrives as an MCP tool error whose
structured content is `{code, retry_mode, message, fix, ...}`; a
presentation refusal's `_meta` also carries its detail, display text and
values as the assembler gave them (`_presentation_refusal_outcome`).
`_refusal_outcome` normalises both into the graph's `{"outcome":
"refusal", "refusal": {code, retry_mode, fix, advice, message, origin}}` so
the execute node branches on one grammar, plus the refusal's own
`retry_after_s` and `limit_name` when it names them.
`origin` says who declined: `"service"` for a refusal an MCP service
returned, `"harness"` for those this module builds itself
(`unknown_tool`, and `resolved_revision_unavailable`,
`provenance_unavailable` or `stored_card_unreadable` for a card it withholds
after the platform accepted the write).

Retries: `McpExecutor` retries a `retry_after_delay` refusal on the plan
executor's own policy (`executor.classify.delay_before_retry`): at most
`MAX_ATTEMPTS_PER_STEP` attempts, each wait drawn with jitter from the
refusal's `retry_after_s`. A full frame row budget refuses every call that
arrives while it is full, and the jitter keeps those calls from retrying
together. The attempts and waits together stay within the tool's own call
deadline (`McpTimeoutPolicy.call_timeout_s`, 180 s for `get_data`): a retry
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
import json
import logging
import random
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import partial
from http import HTTPStatus
from typing import Any

from analysis_mcp.runner_client import DerivedUnread
from analysis_mcp.tool_errors import ToolErrorCode as AnalysisCode
from common.auth import bearer_token
from common.held_back import held_back_of
from common.held_note import (
    drawn_window,
    held_period,
    held_runs,
    period_year,
    reaches,
)
from common.live_apis import LiveApisError, LiveApisNotConfigured
from common.materialisation import (
    FrameExpired,
    FrameIntegrityError,
    FrameRef,
    FrameTooLarge,
    StoredFrameTrace,
    get_store,
)
from common.mcp_telemetry import WRITE_TOKEN_KEY
from common.period_note import period_note
from common.recipe import RecipeAnchorError, RecipeError, build_recipe
from common.refusal import REFUSAL_META_KEY, refusal_code
from common.telemetry import root_if_span_ended, start_telemetry_flush
from compiler.caller_clients import CallerClients, session_call_meta
from compiler.surface import (
    ProgressCallback,
    ProgressReport,
    ToolSurfaceUnavailableError,
    deliver_progress,
    mcp_progress_handler,
    note_spec_use,
    record_tool_failure,
    record_tool_result,
    retryable_failure,
    stated_spec_id,
)
from data_mcp.mint_admission import (
    BACKGROUND_ADMISSION,
    MINT_ADMISSION_META_KEY,
    background_outcome,
)
from data_mcp.mint_recovery import DatasetVersions, recover_mint_record
from data_mcp.search_result import SEARCH_CONTEXT_META_KEY, SEARCH_ENVELOPE_META_KEY
from data_mcp.search_tool import SearchContext
from dfo_frame_grammar.grammar import parse_time_period
from executor.classify import MAX_ATTEMPTS_PER_STEP, Jitter, delay_before_retry
from executor.completion import FramePublished, PublishFault
from fastmcp import Client
from google.api_core.exceptions import (
    GoogleAPICallError,
    GoogleAPIError,
    RetryError,
    ServerError,
    TooManyRequests,
)
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT, ErrorData
from presentation_mcp.assembler_holder import get_assembler
from presentation_mcp.client import PlatformAssembler
from presentation_mcp.platform_contract import (
    RESOLVED_PAYLOAD_META_KEY,
    NormalFormConflict,
    Refusal,
    RetryMode,
)

from harness.conversation import (
    current_caller_turn,
    current_conversation_id,
    current_conversation_key,
)
from harness.db.best_effort import bounded_read
from harness.derived_frames import derived_recipe, derived_warnings
from harness.mcp_deadlines import McpTimeoutPolicy
from harness.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    CardLineages,
    Lineage,
    ProvenanceStore,
    data_artifact,
    manifest_with_stat_vars,
    merged_manifest,
    retrieval_frame_ref,
    summed_stat_var_count,
)
from harness.recipe_replay import PublishFrame
from harness.rolling_cards import (
    AdmittedWrite,
    CardReplay,
    CardWithheld,
    RollingCards,
    resolved_basis,
    written_title_refusal,
)
from harness.scope_choices import served_facts
from harness.settings import Settings
from harness.tool_contracts import (
    _PRESENTATION_TOOLS,
    _SEVERITY_TO_WIRE,
    REFUSAL_ORIGIN_SERVICE,
    HarnessCode,
    ResolverError,
    _float_or_none,
    harness_refusal,
    resolver_digest,
)
from harness.wire import RetryMode as WireRetryMode
from harness.wire import log_unreadable_card, stored_card_fault

logger = logging.getLogger(__name__)

# Whether the `get_data` attempt `_retried` is running under its deadline has
# left its `dfo.tool_result` observation; `_recorded_get_data` sets it once it
# has. An attempt the deadline cancels before then is recorded as `timeout` by
# `_retried`.
_attempt_recorded: ContextVar[bool] = ContextVar("_attempt_recorded", default=False)

# The deadline budget `_retried` runs a retried attempt under, or `None` for a
# first attempt. A cancel that budget made is the attempt's `timeout`, which
# `_retried` records; `_recorded_get_data` records any other cancel as
# `cancelled`.
_attempt_budget: ContextVar[asyncio.Timeout | None] = ContextVar("_attempt_budget", default=None)

# The root an early mint's `dfo.tool_result` goes into when the mint ends after
# the segment of the stream that offered it (`_record_get_data`).
EARLY_MINT_SPAN_NAME = "turn.early_mint"


# A `describe_frame` whose frame's recipe could not be read just now.
_DESCRIBE_PENDING_MESSAGE = (
    "Whether this frame follows the latest data could not be worked out just now, so it "
    "was not described. Asking again shortly may work."
)

# The longest one read of a card's stored lineage may take
# (`McpExecutor._read_card_lineage`). The read is best effort and sits in front
# of the write, so it is bounded on its own, well inside the write's budget.
_LINEAGE_READ_BUDGET_S = 2.0

# The source the card names when neither the manifest nor the chart names one.
_UNKNOWN_SOURCE = "Unknown source"

# The licence a card's source states when its manifest citation carries none.
_LICENCE_NOT_STATED = "not stated by the platform"

# The last line of the content block presentation-mcp appends to a create's
# text, the same token as the structured content's `WRITE_TOKEN_KEY`.
_WRITE_TOKEN_LINE = re.compile(rf"{WRITE_TOKEN_KEY}: \S+\s*$")


def _without_write_token_text(content: list[Any]) -> list[Any]:
    """`content` without the text block that carries a create's write token
    on its last line, so no summary or refusal text read from the content
    can repeat the token."""
    return [
        block for block in content if not _WRITE_TOKEN_LINE.search(getattr(block, "text", "") or "")
    ]


def _canonical_arguments(arguments: dict[str, Any]) -> str:
    """A stable string for "the same call again": sorted keys, no
    whitespace, and no write token, which is a secret and names nothing
    about the call. Good enough to key a repeat-timeout memory by, not
    meant to be read back."""
    keyed = {key: value for key, value in arguments.items() if key != WRITE_TOKEN_KEY}
    return json.dumps(keyed, sort_keys=True, separators=(",", ":"), default=str)


class _McpTimeoutError(MCPError):
    """`MCPError` re-raised with which tool hit its pinned deadline, and a
    key identifying the call itself (tool + its own arguments).
    `harness.studio_translate._stream_fatal` reads `timeout_tool`/
    `timeout_key` (duck typed, the same way it reads
    `ResolverError`/`PlanInvalidError`'s `.refusal`) to tell a timeout apart
    from an unclassifiable crash and to remember, per conversation, whether
    the SAME call has timed out before -- two different `search` calls
    timing out is evidence the service itself is slow, still worth a wait;
    the identical call timing out twice means the wait already didn't help."""

    def __init__(self, error: ErrorData, *, tool: str, arguments: dict[str, Any]) -> None:
        super().__init__(code=error.code, message=error.message, data=error.data)
        self.timeout_tool = tool
        self.timeout_key = f"{tool}:{_canonical_arguments(arguments)}"


async def _call_tool(
    client: Client,
    tool: str,
    arguments: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Any:
    """`client.call_tool`, raising `_McpTimeoutError` in place of a bare
    `MCPError` when it is one, and a `ToolSurfaceUnavailableError` in place of
    the bare `RuntimeError` fastmcp raises when the MCP session ends under the
    call or its connection fails, retryable unless a permanent fault is in its
    cause chain (`compiler.surface.retryable_failure`). `raise_on_error=False` only suppresses a
    tool-level error result; the per-tool deadline
    (`compiler.capabilities.call_timeouts()`, else `Settings.
    mcp_call_timeout_s`) elapsing still raises `MCPError`, with mcp's
    `REQUEST_TIMEOUT` code and no refusal body. `on_progress` hears the
    call's progress notifications (`compiler.surface.mcp_progress_handler`).
    `meta` joins the request's `_meta` beside the turn's session."""
    try:
        return await client.call_tool(
            tool,
            arguments,
            meta={**session_call_meta(client), **(meta or {})},
            progress_handler=mcp_progress_handler(on_progress),
            raise_on_error=False,
        )
    except MCPError as exc:
        if exc.error.code == REQUEST_TIMEOUT:
            raise _McpTimeoutError(exc.error, tool=tool, arguments=arguments) from exc
        raise
    except RuntimeError as exc:
        # fastmcp ends a call whose session task finished, or whose connection
        # failed, with a bare `RuntimeError`. The surface marks such a failure
        # retryable by the same rule, so this does too.
        raise ToolSurfaceUnavailableError(
            f"could not call {tool!r}: {exc}", retryable=retryable_failure(exc)
        ) from exc


def _record_get_data(record: Callable[..., None], *, background: bool) -> None:
    """Add a `get_data` call's `dfo.tool_result` with `record`. A background
    call (an early mint) can finish after the stream that offered it ended
    its segment, so its observation goes into a short-lived root on the
    turn's trace (`common.telemetry.root_if_span_ended`), and no flush of
    that stream is left to export it. The call starts a flush and does not
    wait for it (`start_telemetry_flush`). A mint that ends while its
    response waits for it (`harness.early_mint.EarlyMints.settle`) then
    finishes inside that wait, whose own flush exports it."""
    if not background:
        record()
        return
    with root_if_span_ended(EARLY_MINT_SPAN_NAME) as rooted:
        record(background=True)
    if rooted:
        start_telemetry_flush()


async def _call_held(
    clients: CallerClients,
    client: Client,
    tool: str,
    arguments: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Any:
    """`_call_tool` against `client` -- `clients`' held client for the
    current conversation turn (`current_caller_turn`) -- evicting it from `clients` when the call fails
    for any reason but its own read timeout.

    A timeout says only that this one call ran past its deadline
    (`get_data`'s mint can legitimately take up to 180s); it says nothing
    about whether the client underneath still works, so it is left alone
    and re-raised as `_McpTimeoutError`, the same client still cached for
    the next call. Any other exception -- a transport error, a protocol
    failure -- means the client itself is the problem: reusing it again
    would just repeat the same failure for the rest of the conversation, so
    it is evicted and the next `get()` reconnects instead.

    This is not the same as `client` being disconnected here: `discard` only
    marks it, since a sibling call sharing this turn's client may
    still be in flight on it. Whichever call is holding `client` -- this one
    included -- releases it back to `clients` with `release`; the caller of
    `_call_held` owns that pairing, since it is the one that called `get()`
    in the first place.
    """
    try:
        return await _call_tool(client, tool, arguments, on_progress=on_progress, meta=meta)
    except _McpTimeoutError:
        raise
    except Exception:
        logger.warning(
            "%r failed on its held client for a reason other than its own timeout; "
            "discarding that client so the next call reconnects instead of repeating "
            "the same failure",
            tool,
            exc_info=True,
        )
        await clients.discard(client)
        raise


class McpResolver:
    """data-mcp `search` behind the `search` tool's `Resolver` protocol
    (`harness.orchestrator_tools`)."""

    def __init__(self, *, settings: Settings) -> None:
        self._url = settings.data_mcp_url
        # Resolved once, here. By the time a resolver/executor is
        # constructed, `harness.server.create_app` has already called
        # `common.auth.apply_gate` on every mount, so the process-wide
        # policy is settled (`None` when the gate is disabled).
        self._token = bearer_token()
        self._policy = McpTimeoutPolicy(settings=settings)
        # One held client per conversation turn (`current_caller_turn`) -- see
        # the module docstring's "Clients" note.
        self._clients = CallerClients(
            lambda caller: self._policy.client(
                self._url, auth=self._token, caller=caller, tool="search"
            ),
            caller=current_caller_turn,
        )

    async def aclose(self) -> None:
        """Release every held `search` client, of every conversation turn.

        Unlike `McpExecutor.aclose` -- routed to from `_lifespan` shutdown
        through `StudioRunner.aclose` -- no caller on the served path holds
        a reference to the `McpResolver` `harness.server.create_app` builds,
        so nothing calls this one yet. A caller that keeps its own
        `McpResolver` past a single conversation must call this to release
        its clients.
        """
        await self._clients.aclose()

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]:
        """Call data-mcp `search` and digest the envelope it returns.

        A raw-text search (`raw_text`) sends `question` alone, for Search to
        read itself. A parsed search sends `parts` alone and no raw query;
        `question` is None for it.

        `context` rides in the request's `_meta` under
        `SEARCH_CONTEXT_META_KEY`, where data-mcp reads it and the tool's
        input schema, which outside clients see, does not name it.
        """
        if raw_text:
            # The orchestrator's `text` search: Search reads `question` itself
            # through its raw-text door, so no decomposition is sent.
            arguments: dict[str, Any] = {"raw_query": question}
        elif not parts:
            # Refused here rather than sending `search` an empty `parts`, which
            # the tool's own schema rejects with a raw MCP validation failure
            # the caller cannot present.
            raise ResolverError(
                "search needs at least one decomposed part; none were supplied",
                refusal={
                    "code": HarnessCode.NO_SEARCH_PARTS.value,
                    "retry_mode": "do_not_retry",
                    "fix": {"detail": "the question could not be decomposed into search parts"},
                },
            )
        else:
            arguments = {"parts": parts}
        client = await self._clients.get()
        try:
            result = await _call_held(
                self._clients,
                client,
                "search",
                arguments,
                meta=(
                    {SEARCH_CONTEXT_META_KEY: context.model_dump(mode="json", exclude_none=True)}
                    if context is not None
                    else None
                ),
            )
        finally:
            await self._clients.release(client)
        if result.is_error:
            refusal = result.structured_content or {}
            raise ResolverError(f"search refused: {refusal}", refusal=refusal)
        # `structuredContent` is the small answer a host may show a model.
        # The upstream envelope this reads rides in `_meta`.
        envelope = (result.meta or {}).get(SEARCH_ENVELOPE_META_KEY)
        if not isinstance(envelope, dict):
            raise ResolverError(
                f"search succeeded but carried no envelope under _meta[{SEARCH_ENVELOPE_META_KEY!r}]"
            )
        return resolver_digest(envelope)


def _held_to_its_resolved_periods(
    intent: Mapping[str, Any], outcome: dict[str, Any]
) -> dict[str, Any]:
    """`outcome`, a stored card whose intent states a relative period, or the
    refusal of its title when it names a period the platform resolved for it
    (`harness.rolling_cards.written_title_refusal`). `intent` is the card as
    stored (`AdmittedWrite.stored_card`): for a revise, the stored intent with
    the patch merged in, or the patch alone when the stored intent could not be
    read, judged against the title the new revision drew when it names none.

    The periods exist only once the platform has stored the card, so a refused
    card stays stored there as a revision no canvas shows, as a card withheld
    for its provenance does.
    """
    component = outcome["component"]
    drawn = (component.get("payload") or {}).get("component") or {}
    refusal = written_title_refusal(
        intent,
        title=intent.get("title") or (drawn.get("title") or {}).get("text"),
        window=(component.get("fact_summary") or {}).get("window"),
        basis=resolved_basis(component.get("payload")),
    )
    if refusal is None:
        return outcome
    logger.warning(
        "write_component withheld for component_id=%r: its title names %s, a period "
        "resolved from the latest data",
        component.get("component_id"),
        refusal["fix"]["period"],
    )
    return {"outcome": "refusal", "refusal": refusal}


# The store faults a later read may not meet: a transport error, and the
# throttling, server errors and exhausted retries of Google Cloud Storage. Its
# request timeout is one more (`_transient_store_fault`): an error with code
# 408, which google.api_core raises as a bare `GoogleAPICallError`, having no
# class of its own for it.
_TRANSIENT_STORE_FAULTS = (OSError, TooManyRequests, ServerError, RetryError)


def _transient_store_fault(exc: Exception) -> bool:
    """Whether `exc`, a frame store fault, may not meet a later read."""
    if isinstance(exc, GoogleAPICallError) and exc.code == HTTPStatus.REQUEST_TIMEOUT:
        return True
    return isinstance(exc, _TRANSIENT_STORE_FAULTS)


# Every fault of the frame store `_store_fault` classifies.
_STORE_FAULTS = (FrameExpired, FrameIntegrityError, FrameTooLarge, GoogleAPIError, OSError)

# The codes of a derived frame dfo-apis does not hold, or holds no rows of any more.
_UNHELD_DERIVED_CODES = frozenset({"snapshot_not_found", "snapshot_revoked", "artifact_expired"})
# The `spec_id` prefix of a frame an analysis verb computed.
_DERIVED_PREFIX = "ops_"


def _store_fault(frame: FrameRef, exc: Exception) -> PublishFault:
    """The fault a frame store failure while publishing `frame` is, the same
    whether it came building the recipe or reading the frame to publish.

    A store that cannot be reached now is retryable (`store_unavailable`).
    A frame it no longer holds cannot be replayed (`replay_unavailable`); a
    stored object that fails the store's checks (`frame_integrity_failed`)
    or is over its ceilings (`frame_too_large`) reads the same on every try.
    Any other refusal of the store is final too (`store_refused`).
    """
    if isinstance(exc, FrameExpired):
        return _replay_unavailable(frame, str(exc))
    if isinstance(exc, FrameIntegrityError):
        return PublishFault(
            code=AnalysisCode.FRAME_INTEGRITY_FAILED.value, reason=str(exc), retryable=False
        )
    if isinstance(exc, FrameTooLarge):
        return PublishFault(
            code=AnalysisCode.FRAME_TOO_LARGE.value, reason=str(exc), retryable=False
        )
    if _transient_store_fault(exc):
        return PublishFault(
            code=HarnessCode.STORE_UNAVAILABLE.value, reason=str(exc), retryable=True
        )
    return PublishFault(code=HarnessCode.STORE_REFUSED.value, reason=str(exc), retryable=False)


async def _replay_recipe(
    frame: FrameRef, *, trace: StoredFrameTrace, dataset_versions: DatasetVersions | None
) -> dict[str, Any] | PublishFault:
    """The replay recipe the store's traces build for `frame`, held in the store
    under `trace`, or the fault that kept it from being built
    (`McpExecutor.publish_result`).

    A root the store holds no mint record for has one rebuilt from its
    dataset's stored versions (`dataset_versions`, through
    `data_mcp.mint_recovery.recover_mint_record`), as `harness.recipe_backfill`
    does; without `dataset_versions` such a root leaves the recipe unbuildable.
    A versions read that fails is `dataset_versions_unavailable`, retryable
    when apis says so. A rolling frame whose populations name a dataset no
    rolling period of its tree reads has no anchor of its own, and its recipe
    is the one `build_recipe` puts on its `RecipeAnchorError`, with a null
    `anchor`, as `harness.rolling_cards.RollingCards.frame` reads it."""
    store = get_store()
    recover = (
        None
        if dataset_versions is None
        else partial(recover_mint_record, dataset_versions=dataset_versions, store=store)
    )
    try:
        return await build_recipe(frame, store=store, trace=trace, recover=recover)
    except (LiveApisError, LiveApisNotConfigured) as exc:
        retryable = isinstance(exc, LiveApisError) and exc.retryable
        return PublishFault(
            code=HarnessCode.DATASET_VERSIONS_UNAVAILABLE.value,
            reason=str(exc),
            retryable=retryable,
        )
    except RecipeError as exc:
        if isinstance(exc, RecipeAnchorError) and exc.recipe is not None:
            return exc.recipe
        return PublishFault(
            code=HarnessCode.RECIPE_UNBUILDABLE.value, reason=str(exc), retryable=False
        )
    except _STORE_FAULTS as exc:
        return _store_fault(frame, exc)


async def _runner_publication(frame: FrameRef) -> FramePublished | PublishFault:
    """`frame` as dfo-apis' analysis runner published it, with the recipe it
    stored beside it (`harness.derived_frames.derived_recipe`), or why it holds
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


def _replay_unavailable(frame: FrameRef, why: str) -> PublishFault:
    return PublishFault(
        code=HarnessCode.REPLAY_UNAVAILABLE.value,
        reason=f"frame {frame.spec_id}/{frame.content_version} cannot be replayed: {why}",
        retryable=False,
    )


@dataclasses.dataclass(frozen=True)
class _Written:
    """A `write_component` the platform stored, before its card is
    assembled: the result's model vocabulary, its resolved revision, the
    create's write token and the arguments sent. `McpExecutor._write`
    returns it through `_retried` to `__call__` alone, which assembles it
    (`_drawn`)."""

    body: dict[str, Any]
    envelope: dict[str, Any]
    write_token: Any
    args: dict[str, Any]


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

    Writes every fetched manifest into `provenance` (`harness.provenance.
    ProvenanceStore`), keyed by frame reference, so a later `write_component`
    on that frame can assemble wire provenance without re-fetching. That
    store is shared with `harness.studio_translate._RecordingSurface`, the
    approved-plan path's own writer, and `_assemble_component` below reads
    from it whichever path retrieved the frame.

    A `write_component` on a frame the store does not hold first puts back
    the lineage stored with the conversation's cards (`card_lineages`,
    `_restore_card_lineage`), so an edit on another instance or after a
    restart reads the card's frame as the instance that drew it did. A drawn
    card's outcome carries its frame's `harness.provenance.CardLineage` under
    `CARD_LINEAGE_KEY`, for the card's write to commit with it; the store
    keeps the first one a card commits. Restoring is best effort: a read that
    finds nothing or fails leaves the write as it would be with no lineage
    store.

    Every `write_component` passes `harness.rolling_cards.RollingCards.admit`
    before it is sent (`_admitted_write`), whoever asked for it. A card whose
    period follows the latest data is written on the frame of the series it
    draws, replayed through `card_replay` when that is another frame than the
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
        card_replay: CardReplay | None = None,
        publish_frame: PublishFrame | None = None,
        dataset_versions: DatasetVersions | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Jitter = random.uniform,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sleep = sleep
        self._jitter = jitter
        self._clock = clock
        # `publish_result`'s door to apis: `publish_frame` when given,
        # else the process's `PlatformAssembler` (`_publisher`).
        self._publish_frame = publish_frame
        # Reads a dataset's stored versions, to rebuild the mint record of a
        # root `publish_result`'s recipe needs (`_replay_recipe`).
        self._dataset_versions = dataset_versions
        self._data_url = settings.data_mcp_url
        self._presentation_url = settings.presentation_mcp_url
        # See `McpResolver.__init__` above. Resolved once, after
        # `create_app` has already gated every mount.
        self._token = bearer_token()
        self._policy = McpTimeoutPolicy(settings=settings)
        # `harness.server.create_app` builds one `ProvenanceStore` and passes
        # it here and to `_RecordingSurface` alike; a caller with no plan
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
        # frames and replays they have found, shared by every conversation.
        self._rolling_cards = RollingCards(replay=card_replay, clock=clock)
        # One held client per conversation turn (`current_caller_turn`) per
        # mount/tool -- see the module docstring's "Clients" note. `get_data`
        # gets its own held client because it carries a pinned call deadline
        # (`McpTimeoutPolicy.client`'s per-tool row): 180s for its mint
        # budget.
        self._presentation_clients = CallerClients(
            # No single tool: this client serves `describe_frame` /
            # `write_component` / `describe_component` across a whole turn,
            # so it gets the general default
            # (`McpTimeoutPolicy.client`'s `tool=None` case).
            lambda caller: self._policy.client(
                self._presentation_url, auth=self._token, caller=caller
            ),
            caller=current_caller_turn,
        )
        self._get_data_clients = CallerClients(
            lambda caller: self._policy.client(
                self._data_url, auth=self._token, caller=caller, tool="get_data"
            ),
            caller=current_caller_turn,
        )

    async def aclose(self) -> None:
        """Release every held client, of every conversation turn, across both.

        Called once, from `harness.server._lifespan`'s shutdown, through
        `StudioRunner.aclose` -> `_RecordingExecutor.aclose` -> here.
        """
        await self._presentation_clients.aclose()
        await self._get_data_clients.aclose()

    async def publish_result(self, frame: FrameRef) -> FramePublished | PublishFault:
        """See that the derived `frame` is published to apis with its replay
        recipe: the completion gate's publisher
        (`executor.completion.ResultPublisher`).

        dfo-apis' analysis runner computes every derived frame and stores it
        with its recipe, so a frame the store does not hold has its recipe read
        back from dfo-apis (`_runner_publication`). No service writes a derived
        pair to the store; one the store still holds is published with the
        recipe built from the store (`_publish_held`). A store that cannot be
        reached now is a retryable fault, and every other fault of the store is
        final (`_store_fault`).
        """
        try:
            trace = await get_store().get_trace(frame)
        except _STORE_FAULTS as exc:
            return _store_fault(frame, exc)
        if trace is None:
            return await _runner_publication(frame)
        return await self._publish_held(frame, trace)

    async def _publish_held(
        self, frame: FrameRef, trace: StoredFrameTrace
    ) -> FramePublished | PublishFault:
        """Publish the derived `frame` the store holds under `trace` with the replay
        recipe built from the store.

        No assembler to publish through (`publish_unavailable`) and a refusal
        apis says to retry (a transport failure among them) are retryable
        faults. A fault of the store is sorted by `_store_fault`. A recipe that
        cannot be built from the traces the run wrote (`recipe_unbuildable`),
        apis holding the frame under a recipe of another normal form
        (`recipe_normal_form_conflict`), and any other refusal, an oversized
        recipe's among them, are final.
        """
        recipe = await _replay_recipe(frame, trace=trace, dataset_versions=self._dataset_versions)
        if isinstance(recipe, PublishFault):
            return recipe
        publisher = self._publisher()
        if publisher is None:
            return PublishFault(
                code=HarnessCode.PUBLISH_UNAVAILABLE.value,
                reason="presentation-mcp has wired no assembler in this process",
                retryable=True,
            )
        try:
            published = await publisher(
                spec_id=frame.spec_id, content_version=frame.content_version, recipe=recipe
            )
        except _STORE_FAULTS as exc:
            return _store_fault(frame, exc)
        if isinstance(published, Refusal):
            return PublishFault(
                code=published.error,
                reason=published.detail,
                retryable=published.retry is RetryMode.RETRY_AFTER_DELAY,
                retry_after_s=published.retry_after_s,
            )
        if isinstance(published, NormalFormConflict):
            return PublishFault(
                code=HarnessCode.RECIPE_NORMAL_FORM_CONFLICT.value,
                reason=published.detail,
                retryable=False,
            )
        return FramePublished(replay_key=recipe["replay_key"])

    def _publisher(self) -> PublishFrame | None:
        """`publish_frame` when given, else the `publish_frame` of the
        `PlatformAssembler` presentation-mcp's lifespan wires, so a frame this
        publishes is in the memo `describe_frame` and `write_component` read,
        and they publish it no more. `None` while none is wired."""
        if self._publish_frame is not None:
            return self._publish_frame
        try:
            assembler = get_assembler()
        except RuntimeError:
            return None
        return assembler.publish_frame if isinstance(assembler, PlatformAssembler) else None

    async def _presentation_client(self) -> Client:
        return await self._presentation_clients.get()

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run one plan step; `on_progress` hears its MCP progress notifications
        and a report naming each retry before its wait starts.

        A `retry_after_delay` refusal that `_safe_to_repeat` allows is retried
        while `executor.classify.delay_before_retry` names a wait and the time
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
            hint = _complete_frame({"frame_ref": args.get(CARD_FRAME_KEY)})
            args = {key: value for key, value in args.items() if key != CARD_FRAME_KEY}
            restored = await self._restore_card_lineage(args, hint=hint)
            named = restored.named
            try:
                admitted = await self._admitted_write(args)
            except CardWithheld as withheld:
                return {"outcome": "refusal", "refusal": withheld.refusal}
            sent = await self._retried(
                tool, admitted.args, on_progress=on_progress, call=self._write
            )
            outcome = (
                await self._drawn(sent, read=restored.read) if isinstance(sent, _Written) else sent
            )
            card = outcome.pop(CARD_LINEAGE_KEY, None)
            if card is not None and restored.carry:
                outcome[CARD_LINEAGE_KEY] = (
                    dataclasses.replace(card, requested=named)
                    if named is not None and named != card.frame
                    else card
                )
            if admitted.stored_card is not None and outcome.get("outcome") == "ok":
                return _held_to_its_resolved_periods(admitted.stored_card, outcome)
            return outcome
        return await self._retried(tool, args, on_progress=on_progress, call=self._attempt)

    async def _retried[T: Mapping[str, Any] | _Written](
        self,
        tool: str,
        args: dict[str, Any],
        *,
        on_progress: ProgressCallback | None,
        call: Callable[..., Awaitable[T]],
    ) -> T:
        """One call of `tool` through `call` (`_attempt`, or `_write` for a
        `write_component`) and the retries `__call__` describes."""
        deadline_s = self._policy.call_timeout_s(tool)
        started = self._clock()
        outcome = await call(tool, args, on_progress=on_progress)
        for attempt in range(MAX_ATTEMPTS_PER_STEP - 1):
            refusal = _refusal_of(outcome)
            if refusal is None or not _safe_to_repeat(tool, refusal):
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
            _attempt_recorded.set(False)
            try:
                async with asyncio.timeout(deadline_s - (self._clock() - started)) as budget:
                    token = _attempt_budget.set(budget)
                    try:
                        outcome = await call(tool, args, on_progress=on_progress)
                    finally:
                        _attempt_budget.reset(token)
            except TimeoutError as exc:
                if not budget.expired():
                    raise
                if tool == "get_data" and not _attempt_recorded.get():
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
        """One `get_data` call with `args`, its mint marked background, and the
        outcome as a word (`data_mcp.mint_admission.background_outcome`):
        data-mcp's `"minted"`, `"queued"`, `"posted"` or `"joined"` (a POST of
        the same request was already open), `"declined"` when apis had no room
        for it, or another refusal's code. data-mcp answers `"posted"` as soon as the mint POST is
        written out, so apis' own answer, a decline included, mostly arrives
        after this returns; data-mcp logs it (`background mint answered`).

        The mark rides the request `_meta` (`data_mcp.mint_admission`), so apis
        admits the mint only while it has room and declines it at once
        otherwise, and data-mcp answers once the mint POST has been written
        out, keeping the POST itself open until apis answers. Sent
        once, without `_retried`, and nothing is
        written to the provenance store: the call only warms the frame
        execution will ask for (`harness.early_mint`). It adds one
        `dfo.tool_result` marked background, inside a `turn.early_mint` root
        on the turn's trace when it ends after the segment that offered it
        (`_record_get_data`), and the turn hears no fetched spec from it. A
        failed call raises, as `_call_held` does.
        """
        result = await self._recorded_get_data(args, background=True)
        return background_outcome(result.structured_content)

    async def _restore_card_lineage(
        self, args: Mapping[str, Any], *, hint: tuple[str, str] | None
    ) -> _Restore:
        """Put back the stored lineage a `write_component` reads when the store
        does not hold it, before the write is sent, so the rolling-card rules
        (`_admitted_write`) and the card's assembly (`_assemble_component`)
        read it from the store. Returns the frame the write named, when it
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
        named = hint if revise else _complete_frame(args.get("intent"))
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
        attempt that the write waits for at most `_LINEAGE_READ_BUDGET_S`. A
        read that fails, whatever the cause, is logged and reads as none
        stored. One that runs past the budget reads as none too: it runs as a
        task of its own, so a connection that stalls while the read is
        cancelled holds up only that task, which is left to finish its cleanup
        and logged if it fails (`harness.db.best_effort.bounded_read`)."""
        assert self._card_lineages is not None
        return await bounded_read(
            self._card_lineages.card_lineage(*key, component_id=component_id, frame=frame),
            budget_s=_LINEAGE_READ_BUDGET_S,
            held=self._abandoned_reads,
            logger=logger,
            what=lambda: (
                "write_component goes on without a stored lineage: reading the card "
                f"lineage of component_id={component_id!r} frame={frame!r}"
            ),
        )

    async def _drawn(self, written: _Written, *, read: tuple[str, str] | None) -> dict[str, Any]:
        """The outcome of a `write_component` the platform stored, once
        `_retried` and its deadline are done with: the card assembled on the
        lineage the store holds for the frame the platform resolved it to
        (`_resolved_frame`), or the refusal that withholds it.

        When the store lacks that frame (a bare `spec_` id the platform
        resolved, or a frame held under the pair the write named while its
        served pair was evicted), one read puts its stored lineage back first,
        unless `read`, the frame the read before the write ran for, is that
        frame. The write was sent, so a read that fails is logged and the card
        is judged on what the store holds."""
        envelope = written.envelope
        frame = _resolved_frame(envelope)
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
        assembled = await self._assemble_component(reply=written.body, envelope=envelope)
        component = assembled.component if assembled is not None else None
        if (withheld := _withheld_card(component, written.args)) is not None:
            return withheld
        assert assembled is not None and component is not None
        for spec_id in _served_spec_ids(assembled.lineage):
            note_spec_use("drawn", spec_id)
        title = (written.args.get("intent") or {}).get("title") or _envelope_title(envelope)
        summary = f"{component['type']}: {title}" if title else None
        outcome = {"outcome": "ok", "frame_refs": [], "component": component, "summary": summary}
        if isinstance(written.write_token, str) and written.write_token:
            # `_RecordingExecutor.__call__` pops this into the conversation's
            # `write_tokens` before the outcome reaches any other reader.
            outcome[WRITE_TOKEN_KEY] = written.write_token
        # Taken off by `_RecordingExecutor.__call__` too, for the card's write,
        # which commits the lineage the card was assembled from.
        outcome[CARD_LINEAGE_KEY] = CardLineage(
            component_id=str(component["component_id"]),
            frame=assembled.frame,
            lineage=assembled.lineage,
            stat_var_count=assembled.stat_var_count,
            warnings=assembled.warnings,
        )
        return outcome

    async def _admitted_write(self, args: dict[str, Any]) -> AdmittedWrite:
        """The arguments to send for a `write_component` call, under the rules
        for a card whose period follows the latest data
        (`harness.rolling_cards.RollingCards.admit`).

        A write moved to a frame replayed for the card's own series gives that
        frame the lineage of the frame the intent named, because the replay
        computes the same recipe and so rests on the same retrievals and carries
        the same StatVars.

        Raises:
            CardWithheld: A rule refuses the write.
        """
        admitted = await self._rolling_cards.admit(
            args,
            read_view=self._frame_view,
            read_stored=self._stored_component,
            read_window=self._requested_window,
        )
        if admitted.replayed_from is not None:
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
        return admitted

    def _requested_window(self, frame_ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The `requested_window` of the definition `frame_ref` was retrieved
        for, from the retrieval's manifest in the provenance store. `None` for
        a frame with no manifest there, a frame resting on several retrievals,
        and a manifest that states no window."""
        lineage = self._provenance.get(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        if lineage is None or len(lineage) != 1:
            return None
        definition = lineage[0].manifest.get("definition") or {}
        window = (definition.get("identity") or {}).get("requested_window")
        return window if isinstance(window, Mapping) else None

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
        if tool in _PRESENTATION_TOOLS and tool != "write_component":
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
        background: bool = False,
    ) -> Any:
        """One `get_data` call on the conversation's held client, which adds
        one `dfo.tool_result` observation however it ends: its result,
        `timeout`, `cancelled`, or `transport_failed`. A cancel by
        `_retried`'s budget is left for `_retried` to record as `timeout`.
        A `background` call is marked so (`McpExecutor.get_data_in_background`)."""
        meta = {MINT_ADMISSION_META_KEY: BACKGROUND_ADMISSION} if background else None
        client: Client | None = None
        try:
            try:
                client = await self._get_data_clients.get()
                result = await _call_held(
                    self._get_data_clients,
                    client,
                    "get_data",
                    args,
                    on_progress=on_progress,
                    meta=meta,
                )
            except _McpTimeoutError:
                _record_get_data(
                    partial(record_tool_failure, "get_data", outcome="timeout"),
                    background=background,
                )
                _attempt_recorded.set(True)
                raise
            except asyncio.CancelledError:
                budget = _attempt_budget.get()
                if budget is None or not budget.expired():
                    _record_get_data(
                        partial(record_tool_failure, "get_data", outcome="cancelled"),
                        background=background,
                    )
                    _attempt_recorded.set(True)
                raise
            except Exception:
                _record_get_data(
                    partial(record_tool_failure, "get_data", outcome="transport_failed"),
                    background=background,
                )
                _attempt_recorded.set(True)
                raise
            _record_get_data(
                partial(
                    record_tool_result,
                    "get_data",
                    is_error=result.is_error,
                    structured_content=result.structured_content,
                ),
                background=background,
            )
            _attempt_recorded.set(True)
        finally:
            if client is not None:
                await self._get_data_clients.release(client)
        return result

    async def _get_data(
        self, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        result = await self._recorded_get_data(args, on_progress=on_progress)
        if result.is_error:
            return _refusal_outcome(result.structured_content, fallback_text=_result_text(result))
        manifest = await manifest_with_stat_vars(result.structured_content or {})
        # The frame goes straight to describe_frame and charts, which read it from
        # apis under the pair `put_retrieval` returns. The materialisation
        # store holds it under the pair the result states as its `frame_ref`.
        ref = self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=_requested_spec(args),
        )
        store_ref = retrieval_frame_ref(manifest)
        coverage = manifest.get("coverage") or {}
        if None in store_ref.values():
            logger.warning(
                "get_data for spec_id=%r states no complete frame_ref; the frame will be "
                "opened in the materialisation store by the pair dfo-apis serves it under",
                (manifest.get("definition") or {}).get("spec_id"),
            )
        # `served` is how the frame was counted (`served_facts`), which the
        # `fetch` tool keeps on the readings of the spec_id; no model reads it.
        outcome = {
            "outcome": "ok",
            "frame_refs": [ref],
            "store_refs": [store_ref],
            "summary": _manifest_summary(manifest),
            "rows": coverage.get("rows"),
            "warnings": manifest.get("warnings") or [],
            **({"period_note": note} if (note := period_note(coverage)) else {}),
            **({"served": served} if (served := served_facts(manifest)) is not None else {}),
        }
        # Only a built outcome counts as the attempt's result: a retry the
        # budget cancels before this tells the turn of no fetched spec.
        note_spec_use("fetched", stated_spec_id(manifest))
        return outcome

    async def _described_frame(
        self, args: Mapping[str, Any], body: dict[str, Any]
    ) -> dict[str, Any]:
        """The outcome of the `describe_frame` call `args` whose view is `body`, marked
        `rolling` for a frame whose cards are replayed as data moves
        (`RollingCards.frame`). A frame whose recipe read failed in a way a retry may
        mend is refused `transient_unavailable`, since whether it rolls is not known."""
        frame_ref = args.get("frame_ref")
        try:
            rolling = isinstance(frame_ref, Mapping) and await self._rolling_cards.frame(frame_ref)
        except CardWithheld:
            refusal = harness_refusal(
                code=HarnessCode.TRANSIENT_UNAVAILABLE,
                message=_DESCRIBE_PENDING_MESSAGE,
                retry_mode=WireRetryMode.RETRY_AFTER_DELAY,
            )
            return {"outcome": "refusal", "refusal": refusal}
        view = {**body, "rolling": True} if rolling else body
        return {"outcome": "ok", "frame_refs": [], "view": view}

    async def _presentation_call(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None
    ) -> tuple[Any, dict[str, Any], Any]:
        """One call of presentation-mcp's `tool`: the result, its structured
        content, and the create's write token taken off both."""
        if tool in {"write_component", "describe_component"}:
            # The event stream carries the render, and a describe's result is
            # read from its structured content alone, so neither the text
            # projection nor the chart image presentation-mcp sends this
            # undeclared client would reach anybody.
            args = {**args, "include_projection": "none"}
        client = await self._presentation_client()
        try:
            result = await _call_held(
                self._presentation_clients, client, tool, args, on_progress=on_progress
            )
        finally:
            await self._presentation_clients.release(client)
        # A create's write token is a secret: taken off the result here,
        # before anything reads it, and handed on only beside the component.
        body = result.structured_content or {}
        write_token = body.pop(WRITE_TOKEN_KEY, None)
        result.content = _without_write_token_text(result.content)
        return result, body, write_token

    async def _presentation(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """A `describe_frame` or `describe_component` call, in the outcome grammar."""
        result, body, _ = await self._presentation_call(tool, args, on_progress=on_progress)
        if result.is_error:
            return _presentation_refusal_outcome(
                body, result.meta, fallback_text=_result_text(result)
            )
        if tool == "describe_frame":
            return await self._described_frame(args, body)
        envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        # The body is the model vocabulary. The resolved payload holds the
        # labels the platform drew for the revision's relative periods.
        return {
            "outcome": "ok",
            "frame_refs": [],
            "component_body": body,
            "resolved_payload": envelope if isinstance(envelope, dict) else None,
        }

    async def _write(
        self, tool: str, args: dict[str, Any], *, on_progress: ProgressCallback | None = None
    ) -> dict[str, Any] | _Written:
        """One `write_component` call: the refusal in the outcome grammar, or
        the stored write (`_Written`) for `__call__` to assemble once
        `_retried` returns, so restoring the resolved frame's lineage and the
        assembly run outside the call's deadline."""
        result, body, write_token = await self._presentation_call(
            tool, args, on_progress=on_progress
        )
        if result.is_error:
            return _presentation_refusal_outcome(
                body, result.meta, fallback_text=_result_text(result)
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
        return _Written(body=body, envelope=envelope, write_token=write_token, args=args)

    async def _assemble_component(
        self, *, reply: dict[str, Any], envelope: dict[str, Any]
    ) -> _Assembled | None:
        """Build the wire `component.created` body from a `write_component`
        result, with the frame, lineage and stored StatVar count it was built
        from (`_Assembled`).

        `reply` is the result's model vocabulary (`component_id`,
        `revision`, the platform's fact summary) and `envelope` the resolved
        revision presentation-mcp carries beside it in
        `_meta[RESOLVED_PAYLOAD_META_KEY]`. The envelope becomes the wire
        `payload` verbatim and answers `type`, `catalog_version` and the
        frame reference (`provenance.inputs[0]`, the frame the stored intent
        names, which a revise patch does not carry). The wire fact summary is
        mapped from the platform's, and the wire provenance is assembled
        from the cached mint manifest(s) of that frame. A card drawn from a
        derived (`ops_`) frame also states the warnings dfo-apis serves in
        that frame's manifest (`_derived_frame_warnings`), then those the
        step that produced the frame raised (`ProvenanceStore.warnings`),
        after the retrievals' own and each code once, so a failed manifest
        read still states what the step raised.

        A frame resting on several retrievals (a join, a compare) has a
        lineage of several manifests (`harness.provenance.ProvenanceStore`),
        which `merged_manifest` folds into one before the wire shapes are
        built; `_wire_provenance` also lists each retrieval as an input.

        `indicator_count` counts the StatVars of the frame the card draws
        from, which is the count the step that produced the frame declared
        (`ProvenanceStore.stat_var_count`), or, for a
        retrieval's frame held without one, the StatVars its manifest
        summed or, for an unsummed one, resolved.

        Returns `None`, refusing to assemble, when the frame has no lineage.
        It was never linked
        (`harness.graph.answer.link_evidence_to_terminal_frames`, which links
        nothing when a retrieval it rests on has no manifest), the store has
        evicted it, or the envelope names no input frame at all. A card
        built anyway would state a source it cannot support, which is worse
        than no card. `_withheld_card` turns a `None` here into a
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
        frame_warnings = [*await _derived_frame_warnings(frame_ref), *step_warnings]
        component = {
            "component_id": component_id,
            "revision": revision,
            "type": str(envelope["component"].get("type", "")),
            "catalog_version": catalog_version,
            "min_catalog_version": catalog_version,
            "payload": envelope,
            "fact_summary": _wire_fact_summary(
                platform_facts,
                component=envelope["component"],
                component_id=component_id,
                revision=revision,
                manifest=manifest,
                indicator_count=(
                    frame_stat_var_count
                    if frame_stat_var_count is not None
                    else summed_stat_var_count(manifest) or len(_manifest_stat_vars(manifest))
                ),
            ),
            "provenance": _wire_provenance(
                frame_ref=frame_ref,
                lineage=lineage,
                manifest=manifest,
                platform_facts=platform_facts,
                partial_period=_envelope_partial_period(envelope),
                drawn=platform_facts.get("window") or _drawn_window(envelope["component"]),
                frame_warnings=frame_warnings,
            ),
        }
        return _Assembled(
            component=component,
            frame=(frame_ref.get("spec_id"), frame_ref.get("content_version")),
            lineage=lineage,
            stat_var_count=frame_stat_var_count,
            warnings=step_warnings,
        )


def _refusal_of(outcome: Mapping[str, Any] | _Written) -> dict[str, Any] | None:
    """The refusal `outcome` states, or `None` for any other outcome."""
    if isinstance(outcome, _Written) or outcome.get("outcome") != "refusal":
        return None
    return outcome.get("refusal")


def _resolved_frame(envelope: Mapping[str, Any]) -> tuple[str, str] | None:
    """The frame the platform resolved a written card to, the complete pair
    its resolved revision names first (`provenance.inputs[0]`), or `None`."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or []
    return _complete_frame({"frame_ref": inputs[0] if inputs else None})


def _complete_frame(intent: Any) -> tuple[str, str] | None:
    """The `(spec_id, content_version)` of the frame `intent` names, or `None`
    when it names no frame or not both members, such as a bare `spec_` id
    the platform resolves to a pair itself."""
    frame_ref = intent.get("frame_ref") if isinstance(intent, Mapping) else None
    if not isinstance(frame_ref, Mapping):
        return None
    spec_id, content_version = frame_ref.get("spec_id"), frame_ref.get("content_version")
    if (
        isinstance(spec_id, str)
        and spec_id
        and isinstance(content_version, str)
        and content_version
    ):
        return (spec_id, content_version)
    return None


def _served_spec_ids(lineage: Lineage | None) -> list[str]:
    """The spec_id the datasets door serves each retrieval in `lineage`
    under (`ProvenanceInput.served_ref`), once each, so a card drawn from a
    derived frame names the retrievals behind it."""
    served = (member.served_ref["spec_id"] for member in lineage or ())
    return list(dict.fromkeys(spec_id for spec_id in served if spec_id))


def _withheld_card(component: dict[str, Any] | None, args: dict[str, Any]) -> dict[str, Any] | None:
    """The refusal for a `write_component` result the platform accepted and the
    harness will not pass on, or `None` when `component` (as
    `McpExecutor._assemble_component` built it, `None` when no manifest is
    linked to its frame) can be.

    A card the harness cannot read is an orphan the platform stored. The frame
    the call emits (`harness.wire.stored_card_fault`, `component.created` for a
    create and `component.revised` for a revise, which `args` name by its
    `component_id`) cannot be built from it. The refusal is a
    `stored_card_unreadable` one that names the card.
    """
    if component is None:
        return {
            "outcome": "refusal",
            "refusal": harness_refusal(
                code=HarnessCode.PROVENANCE_UNAVAILABLE,
                message=(
                    "no source manifest is linked to this frame; withholding the card "
                    "rather than stating a source it cannot support"
                ),
            ),
        }
    # A revise that patches nothing emits no `component.revised`, so it is
    # judged as a create.
    patch = args.get("intent") if args.get("component_id") else None
    fault = stored_card_fault(
        component, revised_by=patch if isinstance(patch, dict) and patch else None
    )
    if fault is None:
        return None
    log_unreadable_card(logger, component, fault, where="write_component")
    refusal = harness_refusal(
        code=HarnessCode.STORED_CARD_UNREADABLE,
        message=(
            f"the platform stored card {component['component_id']} but it fails the "
            "component contract, so it cannot be shown"
        ),
    )
    refusal["component_id"] = component["component_id"]
    return {"outcome": "refusal", "refusal": refusal}


def _safe_to_repeat(tool: str, refusal: dict[str, Any]) -> bool:
    """Whether a refused `tool` call may be made again.

    `write_component` mints a fresh write token per call, so repeating it after
    a refusal the platform may have committed (`transient_unavailable`, any
    other retryable code) can store a second draft. Only the row budget's
    refusal, whose `fix` carries `rows_requested`, is raised before any write.
    Reads and idempotent mints repeat freely.
    """
    if tool != "write_component":
        return True
    fix = refusal.get("fix")
    return isinstance(fix, dict) and "rows_requested" in fix


def _envelope_title(envelope: dict[str, Any]) -> str | None:
    """The resolved component's title text, or `None` for a member that
    carries no title (a note, a source card)."""
    title = envelope["component"].get("title")
    return title.get("text") if isinstance(title, dict) else None


def _requested_spec(args: Mapping[str, Any]) -> str | None:
    """The spec_id a `get_data` call's `args` ask for, `None` when they name none."""
    spec_id = args.get("spec_id")
    return spec_id if isinstance(spec_id, str) and spec_id else None


def _refusal_outcome(
    structured: dict[str, Any] | None, *, fallback_text: str = "", advice: str | None = None
) -> dict[str, Any]:
    """A service refusal as the executor's `{"outcome": "refusal", ...}`.

    `origin` is `"service"`, since an MCP service minted the refusal. The
    two refusals this module builds itself (`unknown_tool`, and
    `provenance_unavailable` after the platform accepted a write) carry
    `"harness"`, so a consumer can tell who declined. `advice` is display
    text beside the fix (`_presentation_refusal_outcome`).
    """
    body = structured or {}
    fix = body.get("fix")
    refusal: dict[str, Any] = {
        "code": refusal_code(body) or HarnessCode.UNSPECIFIED.value,
        "retry_mode": str(body.get("retry_mode") or "do_not_retry"),
        "origin": REFUSAL_ORIGIN_SERVICE,
        # The graph merges a mapping fix into retried args.
        "fix": fix if isinstance(fix, dict) else None,
        "advice": advice,
        # fastmcp's own arg-validation errors carry NO structured content;
        # without the raw text the replanner redrafts blind.
        "message": str(body.get("message") or fallback_text),
    }
    # Read by `McpExecutor.__call__`'s retry wait, which ignores an unusable value.
    if body.get("retry_after_s") is not None:
        refusal["retry_after_s"] = body["retry_after_s"]
    return {"outcome": "refusal", "refusal": refusal}


def _presentation_refusal_outcome(
    structured: dict[str, Any] | None, meta: dict[str, Any] | None, *, fallback_text: str
) -> dict[str, Any]:
    """A presentation-mcp refusal as `_refusal_outcome` states it.

    presentation-mcp's `_meta` carries the refusal as the assembler gave it,
    beside its code: `detail`, display-text `advice` such as the values the
    platform would accept as `label (ref)` and the violated constraint id,
    and `values`, the mapping fix a retry can use. The refusal's `message` is
    the detail, its `advice` the text and its `fix` the values, or `None`
    when there are none. A refusal that names the limit it crossed, such as
    `resource_exhausted` with `MAX_TABLE_ROWS`, carries it as `limit_name`.
    The envelope in `structured` writes the advice into its message and a
    `request_invalid` fix as the arguments to correct.
    """
    body = structured or {}
    parts = (meta or {}).get(REFUSAL_META_KEY) or {}
    detail, advice, values = parts.get("detail"), parts.get("advice"), parts.get("values")
    outcome = _refusal_outcome(
        {
            **body,
            "message": detail if isinstance(detail, str) else body.get("message"),
            "fix": values if isinstance(values, dict) else None,
        },
        fallback_text=fallback_text,
        advice=advice if isinstance(advice, str) else None,
    )
    if isinstance(limit_name := parts.get("limit_name"), str):
        outcome["refusal"]["limit_name"] = limit_name
    return outcome


def _first_line(text: str, *, limit: int = 160) -> str | None:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if not line:
        return None
    return line if len(line) <= limit else line[: limit - 1] + "\u2026"


def _manifest_summary(manifest: dict[str, Any]) -> str | None:
    """A one-line human result for the Activity feed ("64 observations,
    1960\u20132023 \u00b7 WorldDevelopmentIndicators"), read off the wire
    manifest's coverage, series count and citation, with no model involved."""
    coverage = manifest.get("coverage") or {}
    window = coverage.get("window") or {}
    start, end = window.get("start_year"), window.get("end_year")
    citation = manifest.get("citation")
    citation_text = citation.get("text") if isinstance(citation, dict) else citation
    series_count = manifest.get("series_count")

    extent = []
    if rows := coverage.get("rows"):
        extent.append(f"{rows} observations")
    if start is not None and end is not None:
        extent.append(str(start) if start == end else f"{start}\u2013{end}")
    parts = [", ".join(extent)] if extent else []
    if citation_text:
        parts.append(str(citation_text))
    if series_count and series_count > 1:
        parts.append(f"{series_count} series")
    return _first_line(" \u00b7 ".join(parts)) if parts else None


def _result_text(result: Any) -> str:
    """Plain text of a tool result's content blocks, for refusal fallback."""
    return " ".join(
        text for block in (result.content or []) if (text := getattr(block, "text", ""))
    )


def _wire_fact_summary(
    platform_facts: dict[str, Any],
    *,
    component: dict[str, Any],
    component_id: str,
    revision: int,
    manifest: dict[str, Any] | None,
    indicator_count: int,
) -> dict[str, Any]:
    """The wire fact summary. `indicator_count` is the frame's StatVar count,
    which the label states. Each series carries
    the periods of its first and last values, read from the drawn points:
    a series with gaps starts or ends inside the window. `series_truncated`
    states how many of the card's series the platform's list holds when it
    stopped at its series cap (`series_cut` counts the series left out).
    `unit` is the platform's, forwarded as it is: the unit slot of the card's
    payload."""
    platform_ids = Counter(entry.get("id") for entry in platform_facts.get("series") or [])
    periods = {
        series_id: dated
        for series_id, dated in _endpoint_periods(component).items()
        if platform_ids[series_id] == 1
    }
    series = [
        {
            "id": str(entry.get("id", "")),
            "label": str(entry.get("label") or entry.get("id", "")),
            "point_count": int(entry.get("point_count") or 0),
            "coordinates": {
                key: value
                for key, value in (entry.get("coordinates") or {}).items()
                if isinstance(value, str)
            },
            "first": _float_or_none(entry.get("first_value")),
            "last": _float_or_none(entry.get("last_value")),
            **periods.get(str(entry.get("id", "")), {}),
        }
        for entry in platform_facts.get("series") or []
    ]
    citation = (manifest or {}).get("citation") or {}
    source_label = citation.get("text") or _platform_source(platform_facts) or _UNKNOWN_SOURCE
    total = max(indicator_count, 1)
    summary: dict[str, Any] = {
        "component_id": component_id,
        "revision": revision,
        "series": series,
        "attribution": {
            "label": f"{source_label} · {total} indicator(s)",
            "source_count": max(len(citation.get("sources") or []), 1),
            "indicator_count": total,
        },
    }
    if cut := int(platform_facts.get("series_cut") or 0):
        summary["series_truncated"] = {"showing": len(series), "total": len(series) + cut}
    window = platform_facts.get("window") or _drawn_window(component)
    if window.get("start") and window.get("end"):
        summary["window"] = {"start": str(window["start"]), "end": str(window["end"])}
    if (unit := platform_facts.get("unit")) is not None:
        summary["unit"] = unit
    if defaults := platform_facts.get("defaults"):
        summary["defaults"] = [
            {"pointer": str(entry["pointer"]), "detail": str(entry["detail"])} for entry in defaults
        ]
    return summary


def _endpoint_periods(component: dict[str, Any]) -> dict[str, dict[str, str]]:
    """`{first_period, last_period}` for each drawn series, by id: the
    periods of its first and last observed points, chosen as the platform
    chooses the points its `first_value` and `last_value` come from (a point
    holding a `value`; one marked missing holds none). Only these two
    periods leave the points, never the values between. An endpoint without
    a period gets none, and a series whose id is missing or repeated gets
    nothing, so a period is never attached to another value. Stat cards and
    tables draw no `series` and get nothing."""
    drawn_series = component.get("series") or []
    ids = Counter(drawn.get("id") for drawn in drawn_series)
    periods: dict[str, dict[str, str]] = {}
    for drawn in drawn_series:
        series_id = drawn.get("id")
        if not isinstance(series_id, str) or not series_id or ids[series_id] != 1:
            continue
        observed = [point for point in drawn.get("points") or [] if "value" in point]
        if not observed:
            continue
        endpoints = {
            key: str(point["period"])
            for key, point in (("first_period", observed[0]), ("last_period", observed[-1]))
            if point.get("period") is not None
        }
        if endpoints:
            periods[series_id] = endpoints
    return periods


def _manifest_stat_vars(manifest: dict[str, Any] | None) -> list[str]:
    """The distinct StatVar refs the manifest resolved (manifests may repeat one)."""
    entries = ((manifest or {}).get("trace") or {}).get("resolved_stat_vars") or []
    return list(dict.fromkeys(str(entry["ref"]) for entry in entries if entry.get("ref")))


def _drawn_window(component: dict[str, Any]) -> dict[str, Any]:
    """The periods a chart draws, read from its axis. The platform states no
    window for a bar chart of entities at one period, and that chart draws
    its `period` alone. A point is a one-period window, and an interval
    such as `2018/2022` draws from its start to its end. A table has no
    axis and no window."""
    axis = component.get("x_axis") or component.get("category_axis") or {}
    if window := axis.get("window"):
        return window
    period = axis.get("period")
    if not period:
        return {}
    parsed = parse_time_period(str(period))
    return {"start": parsed.start, "end": parsed.end}


def _platform_source(platform_facts: dict[str, Any]) -> str | None:
    for entry in platform_facts.get("series") or []:
        source = (entry.get("coordinates") or {}).get("provenance")
        if isinstance(source, str) and source:
            return source
    return None


def _envelope_partial_period(envelope: Mapping[str, Any]) -> bool:
    """Whether the resolved revision `envelope` states that a row its card draws
    lies in a period its source marked partial.

    dfo-apis states it on a card without a description as
    `provenance.freshness.partial_period`, and on a card with one as a
    non-empty `description.freshness.partial_periods`. A payload stating
    neither reads false.
    """
    freshness = (envelope.get("provenance") or {}).get("freshness") or {}
    if freshness.get("partial_period") is True:
        return True
    described = ((envelope.get("description") or {}).get("freshness") or {}).get("partial_periods")
    return bool(described)


def _held_periods(lineage: Lineage, *, drawn: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The partial and projected runs the manifests of `lineage` state that
    the card reaches, as wire `HeldPeriod` dicts.

    Each retrieval's runs are read from its own manifest
    (`common.held_note.held_runs`), so a projected run ends where that
    retrieval's frame ends it. A run the card does not reach
    (`common.held_note.reaches`, against `drawn`, the window the card draws
    as `{start, end}` period labels) is dropped, and a drawn (`served`) run
    is cut to the years of `drawn`. A card stating no window end reads the
    span of its manifests' windows instead (`common.held_note.drawn_window`).
    The reply reads the runs the turn's card entry keeps, each from its own
    first year (`harness.studio_state.card_runs`).
    """
    manifests = [member.manifest for member in lineage]
    drawn = drawn_window(drawn, manifests)
    first, last = period_year(drawn.get("start")), period_year(drawn.get("end"))
    held: list[dict[str, Any]] = []
    for fact in held_runs(manifests):
        period = held_period(fact)
        if not reaches(period, drawn=drawn):
            continue
        start_year, end_year = period_year(fact.start), period_year(fact.end)
        if fact.served and first is not None and start_year is not None and start_year < first:
            period["start"] = str(first)
        if fact.served and last is not None and end_year is not None and end_year > last:
            period["end"] = str(last)
        held.append(period)
    return held


def _data_through(manifest: Mapping[str, Any], lineage: Lineage) -> str:
    """The latest reported year of the frame: the year before the earliest
    projected run a retrieval of `lineage` serves (`coverage.held_back`), at
    most the window's end, else the window's end. A card drawing projected
    years only, such as 2028 to 2030 of a served 2026 to 2030 run, states
    2025, a year its rows do not hold, as its label "Reported to 2025 ·
    projected 2026 to 2030" reads.

    The manifest's `coverage.window.end_year` is the served end: dfo-apis
    clamps a range's requested end to the last year the frame's rows hold
    (`materialise.window.compute_applied_window`), and the rows a read holds
    back are cut before that count, so a partial or projected run left out
    does not extend it."""
    window_end = str(((manifest.get("coverage") or {}).get("window") or {}).get("end_year") or "")
    firsts = [
        run.start_year
        for member in lineage
        for run in held_back_of(member.manifest.get("coverage") or {})
        if run.served and run.kind == "projected"
    ]
    if not firsts:
        return window_end
    last_actual = min(firsts) - 1
    window_year = period_year(window_end)
    return str(min(last_actual, window_year) if window_year is not None else last_actual)


async def _derived_frame_warnings(frame_ref: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The warnings dfo-apis serves for the derived (`ops_`) frame `frame_ref`
    (`harness.derived_frames.derived_warnings`), one read per card. Empty for a
    retrieval's frame or a pair that is not complete.

    A failed read logs the frame at WARNING and leaves the card to render
    with its retrievals' warnings and those the step that produced the frame
    raised (`harness.provenance.ProvenanceStore.warnings`).
    """
    spec_id, content_version = frame_ref.get("spec_id"), frame_ref.get("content_version")
    if not (
        isinstance(spec_id, str)
        and spec_id.startswith(_DERIVED_PREFIX)
        and isinstance(content_version, str)
        and content_version
    ):
        return []
    try:
        return await derived_warnings(FrameRef(spec_id=spec_id, content_version=content_version))
    except DerivedUnread as exc:
        logger.warning(
            "card over derived frame spec_id=%r content_version=%r states no frame "
            "warnings: its derived manifest was not read (%s): %s",
            spec_id,
            content_version,
            exc.code,
            exc.detail,
        )
        return []


def _wire_warnings(
    manifest: Mapping[str, Any], frame_warnings: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The card's wire warnings: every warning of `manifest`, the retrievals',
    then each of `frame_warnings` whose code none of those holds, each code once."""
    stated = list(manifest.get("warnings") or [])
    codes = {str(warning.get("code", "unspecified")) for warning in stated}
    for warning in frame_warnings:
        code = str(warning.get("code", "unspecified"))
        if code not in codes:
            codes.add(code)
            stated.append(warning)
    return [
        {
            "code": str(warning.get("code", "unspecified")),
            "severity": _SEVERITY_TO_WIRE.get(str(warning.get("severity", "")), "warn"),
            "message": str(warning.get("message", "")),
            **({"spec_id": str(warning["spec_id"])} if warning.get("spec_id") else {}),
        }
        for warning in stated
    ]


def _wire_provenance(
    *,
    frame_ref: dict[str, Any],
    lineage: Lineage,
    manifest: dict[str, Any],
    platform_facts: dict[str, Any],
    partial_period: bool = False,
    drawn: Mapping[str, Any] | None = None,
    frame_warnings: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Wire provenance built from the manifests actually linked to `frame_ref`.

    `lineage` is never empty and `manifest` is `merged_manifest(lineage)`.
    `_assemble_component` calls this only for a frame that has a lineage,
    since a card that states a source it does not have is worse than no card.

    A frame resting on one retrieval lists itself as the one input, and a
    manifest with no creation time gets today's date as `last_refreshed`. A
    frame resting on several lists itself first, then each retrieval it rests
    on. Its `last_refreshed` is `""` when any retrieval's manifest states no
    creation time, as `data_through` is `""` when the end year is missing.

    Each source's `licence` is the `license` its manifest citation states, or
    `_LICENCE_NOT_STATED` when the field is absent or blank.

    A retrieval, the card's own frame among them, is listed under
    `ProvenanceInput.served_ref`, the pair the datasets door serves, while the
    lineage stays keyed by its frame key.

    `freshness` describes the periods the card draws. `partial_period` is
    true when the card's own resolved revision states a partial period
    (`_envelope_partial_period`) or a partial period the card draws is held
    in `held`. `held` lists the partial and projected runs each retrieval's
    manifest states (`_held_periods`), the drawn ones cut to `drawn`, the
    window the card draws; `data_through` is the latest reported year of the
    frame (`_data_through`).

    `warnings` are the retrievals' (`manifest`'s), then each warning of
    `frame_warnings`, the derived frame's own, whose code they do not hold
    (`_wire_warnings`).
    """
    now = datetime.now(UTC)
    served = {(member.spec_id, member.content_version): member.served_ref for member in lineage}
    own = served.get((frame_ref.get("spec_id"), frame_ref.get("content_version")), frame_ref)
    inputs: list[dict[str, Any]] = (
        [own]
        if own.get("spec_id") and own.get("content_version")
        else [{"spec_id": "unknown", "content_version": "unknown"}]
    )
    if len(lineage) > 1:
        for member_ref in served.values():
            if member_ref["spec_id"] and member_ref["content_version"] and member_ref not in inputs:
                inputs.append(member_ref)
    citation = manifest.get("citation") or {}
    held = _held_periods(lineage, drawn=drawn or {})
    created_at = data_artifact(manifest.get("artifacts") or []).get("created_at")
    if created_at:
        last_refreshed = str(created_at).split("T", maxsplit=1)[0]
    elif len(lineage) > 1:
        last_refreshed = ""
    else:
        last_refreshed = now.isoformat().split("T", maxsplit=1)[0]
    return {
        "inputs": inputs,
        "sources": [
            {
                "id": str(source.get("ref") or source.get("label") or "unknown"),
                "name": str(source.get("label") or source.get("ref") or "unknown"),
                "licence": str(source.get("license") or "").strip() or _LICENCE_NOT_STATED,
            }
            for source in citation.get("sources") or [{}]
        ],
        "freshness": {
            "data_through": _data_through(manifest, lineage),
            "last_refreshed": last_refreshed,
            "partial_period": partial_period
            or any(entry["served"] and entry["status"] == "partial" for entry in held),
            "held": held,
        },
        "warnings": _wire_warnings(manifest, frame_warnings),
        "generated_at": now.isoformat(),
        "citation": str(citation.get("text") or "unknown"),
    }


__all__ = ["McpExecutor", "McpResolver"]
