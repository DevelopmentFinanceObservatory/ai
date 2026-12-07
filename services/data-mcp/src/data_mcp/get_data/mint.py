"""Minting frames through apis: the mint transport, root mints and background mints."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import json
import logging
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Literal

import httpx2
import pyarrow as pa
from common.apis.dcid import ENTITY_DCID_MARKER
from common.materialisation.frame_name import KIND_COLUMNS, WITHOUT_PARTY_TOTALS
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.mcp.refusal import render_validation_errors_without_input
from common.moves.rules import FrameFacts, moves_meta, moves_taker
from common.reading.breakdown_labels import (
    LABELS_READ_DEADLINE_S,
    CellLabels,
    entity_role_columns,
    label_cells,
)
from common.service.call_limit import CallDeadline
from common.service.caller import current_writer
from common.service.logging import JSON_FIELDS
from fastmcp.exceptions import ResourceError
from fastmcp.tools import ToolResult
from mcp.types import ResourceLink, TextContent
from pydantic import ValidationError

from data_mcp.definitions.holder import get_store
from data_mcp.definitions.identity import IdentityMismatch, verify_write
from data_mcp.definitions.protocol import (
    SCHEMA_VERSION,
    DefinitionStoreUnavailable,
    StoredDefinition,
)
from data_mcp.frames.register import (
    DEFAULT_ENRICHMENT,
    ENRICHMENT,
    canonical_columns,
    is_incomplete_rendering,
    materialise_and_register,
    resolved_options,
    select_requested_artifact,
)
from data_mcp.frames.series_statistics import (
    SeriesStatisticsSchemaError,
    continuing_method,
    fetch_series_statistics,
    find_statistics_artifact,
)
from data_mcp.frames.stat_var_list import without_long_stat_var_list
from data_mcp.get_data.admission import (
    BACKGROUND_DECLINED,
    CONSTRAINT_ID_KEY,
    Admission,
    admission_headers,
    background_outcome,
    background_result,
    declined_in_background,
)
from data_mcp.get_data.digest import (
    BreakdownLevel,
    OperationPollNote,
    labelled_warnings,
    render_dcids,
    statistics_needs_fetch,
    summed_family,
    warning_refs,
)
from data_mcp.get_data.ledger import HeldMint, MintLedger
from data_mcp.get_data.manifest import (
    ArtifactEntry,
    DefinitionModel,
    Manifest,
    SeriesStatisticsModel,
    WarningModel,
    strip_manifest,
)
from data_mcp.get_data.models import Breakdown
from data_mcp.get_data.statistics_digest import render_get_data_digest
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.refusals.upstream_map import facet_issues_from
from data_mcp.settings import Settings, settings
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S, current_call_budget
from data_mcp.upstream.errors import UpstreamAuthUnavailable, UpstreamError, UpstreamTransportError
from data_mcp.upstream.graph_wire import NotHeldEntry
from data_mcp.upstream.holder import get_client
from data_mcp.upstream.operations import (
    OnPoll,
    QueuedOperation,
    ResolvedOperation,
    operation_without_waiting,
    resolve_operation_response,
)
from data_mcp.upstream.version_description import fetch_version_description

# What `get_data(stat_vars="sum")` asks apis for: `by` names the columns to keep,
# and apis sums away every summable code axis it does not name, `stat_var` first.
# `time_period` is a column every frame carries and no code axis, so this keeps no
# code axis and apis returns a full collapse: one StatVar ref standing for the
# family, with every entity role column kept (apis never sums across a role).
_SUM_STAT_VARS_GROUPBY: dict[str, Any] = {"by": ["time_period"], "op": "sum"}

StatVarsReading = Literal["sum", "separate"]
# No `UpstreamError` backs a definition-store read failure, so there is no
# call to derive a wait from. Mirrors `search/tool.py`'s constants of the
# same name and value.
_DEFINITION_STORE_RETRY_AFTER_S = 5.0
_DEFINITION_STORE_SERVICE_NAME = "the definition store"

# The current `CallBudget` shares out one call's deadline (`data_mcp.upstream.deadline`). Inside
# its post-mint reserve, the statistics fetch runs only with `_STATISTICS_FLOOR_S` left
# and must finish with `_STATISTICS_RESERVE_S` still unspent, for the digest. The
# description read and the warnings' label read run beside it and end with the same
# reserve unspent.
_STATISTICS_FLOOR_S = 8.0
_STATISTICS_RESERVE_S = 3.0
# The series cells' label read runs after the statistics read, inside its reserve. It
# must end with `_LABELS_RENDER_FLOOR_S` left for rendering and waits at most
# `LABELS_READ_DEADLINE_S`, so a statistics read that spent its whole share still leaves
# the labels about 2s.
_LABELS_RENDER_FLOOR_S = 1.0

# The mints this process holds apis mint slots for on behalf of outside callers,
# on `_deadline_clock`'s time. Tests replace it with an empty one.
_mint_ledger = MintLedger()

# The longest an outside call waits for a mint slot. apis' mint door answers in 0.65 s at
# the median and 4.4 s at the 95th percentile, and 15 of 13,090 mint calls ran past 22 s
# (its `datasets.timings door=mint` lines), so a 5 s wait sees most held mints answer,
# and the POST after it keeps at least 25 s of the external budget's 32 s cap when
# pre-mint work is quick, enough for all but about 0.1% of mints. A longer wait would
# cut short mints apis would have answered, and each of those holds its slot for the
# 125 s window. The wait is sized so the POST keeps at least `min_mint_timeout_s`
# plus `_MINT_WAIT_MARGIN_S`, which absorbs the scheduling overshoot of a wait that
# ends at its last instant, so `_send_mint` does not refuse a POST just admitted.
_MINT_SLOT_WAIT_S = 5.0

# What the slot wait leaves the POST beyond `min_mint_timeout_s`.
_MINT_WAIT_MARGIN_S = 0.5

# How a mint POST ended (`_send_mint`): apis' response, this service's refusal, or
# the `UpstreamError` it raised.
type _MintOutcome = httpx2.Response | ToolRefusal | UpstreamError


@dataclass(eq=False)
class _OpenPost:
    """One mint POST still open (`_post_mint`): the task that sends it, whether its
    body was written out, its ledger slot, when it started, whether its sender's budget
    waits out apis' synchronous mint, and how many calls wait on it. Every call that
    waits on it reads how it ended from `task` itself, which is done before its done
    callback (`_post_ended`) runs.

    The POST runs in a task of its own, under its own bound (`_send_mint`), so the call
    that sent it and the calls that joined it wait on it alike, each until its own
    deadline. It runs while any of them waits, and the last to stop waiting closes it,
    so a POST no call waits on ends when its sender stops waiting. apis runs on a
    mint whose client went away (`_send_mint`).
    A call that stops waiting before the POST answers, sender or joiner alike, refuses
    by the POST's state at that moment (`left_unanswered`).
    """

    task: asyncio.Task[_MintOutcome]
    written: _WrittenOut
    held: HeldMint | None
    started_at: float
    waits_out_sync_mint: bool
    waiting: int = 0

    async def wait(self, timeout_s: float) -> None:
        """Wait up to `timeout_s` for the POST to end, closing it on the way out when no
        other call waits on it."""
        self.waiting += 1
        try:
            await asyncio.wait({self.task}, timeout=max(timeout_s, 0.0))
        finally:
            self.waiting -= 1
            if self.waiting == 0 and not self.task.done():
                self.task.cancel()
                await asyncio.wait({self.task})

    def left_unanswered(self, *, spec_id: str, waited_s: float, now: float) -> ToolRefusal:
        """The refusal of a call that stopped waiting `waited_s` before the POST
        answered, by the POST's state at `now`.

        A POST still open, since another call waits on it, refuses `mint_rejoinable`:
        a repeat call joins it. One closed before its body was written out refuses
        `mint_not_sent`, since apis started nothing. One closed after refuses
        `mint_unanswered`, since apis may still be running it, for the window its
        ledger slot holds the request.
        """
        if not self.task.done():
            return ToolRefusal.mint_rejoinable(
                spec_id=spec_id, waited_s=waited_s, retry_after_s=DEADLINE_RETRY_AFTER_S
            )
        if not self.written.sent:
            return ToolRefusal.mint_not_sent(spec_id=spec_id, retry_after_s=DEADLINE_RETRY_AFTER_S)
        return ToolRefusal.mint_unanswered(
            spec_id=spec_id,
            elapsed_s=now - self.started_at,
            retry_after_s=_unanswered_retry_after_s(self.held, now=now),
            waits_out_sync_mint=self.waits_out_sync_mint,
        )


def _unanswered_retry_after_s(held: HeldMint | None, *, now: float) -> float:
    """The wait a call that got no answer to a written POST is told: what is left at
    `now` of the window its ledger slot `held` holds the request for, and never less
    than `DEADLINE_RETRY_AFTER_S`, which is all a POST the ledger does not count, or one
    whose window has ended, is told."""
    if held is None:
        return DEADLINE_RETRY_AFTER_S
    return max(held.expires_at - now, DEADLINE_RETRY_AFTER_S)


# Each mint POST still open, under its caller class and request key (`_post_mint`).
# Per process. Only the POST that added an entry removes it, when it ends.
_open_mint_posts: dict[tuple[bool, str], _OpenPost] = {}

# How many times `aclose_mints` has closed this process's mint POSTs. A `_post_mint`
# call that began before a close sends no POST after it.
_mint_drains = 0

# Set by `aclose_mints`, cleared by `reopen_mints` as data-mcp's lifespan starts. While
# set, `_post_mint` sends no POST: the upstream client closes after the drain.
_mints_closed = False


def _open_post_for(request_key: str, *, joins_outside: bool) -> _OpenPost | None:
    """The open POST of `request_key` a call joins, or `None`.

    `joins_outside` is true for an outside call, one under a budget that does not wait
    out apis' synchronous mint (`CallBudget.waits_out_sync_mint`), and for a background
    harness call (`get_data_in_background`). Such a call joins an outside POST, else a
    harness POST. An outside call's own deadline bounds its wait on either, and a
    background call answers `joined` at once, since the open POST mints the frame and
    the foreground call that follows mints it again if that POST failed. A foreground
    harness call joins only a harness POST and otherwise sends its own: an outside POST
    can end in a 503 or 504 under the outside deadline, while within one apis instance
    the harness POST waits on the build the outside POST started and charges it to
    Studio (apis `RebuildFlights.turn`), so the request is still built once there.
    """
    for post_outside in (True, False) if joins_outside else (False,):
        open_post = _open_mint_posts.get((post_outside, request_key))
        if open_post is not None:
            return open_post
    return None


logger = logging.getLogger(__name__)

# The warning logged when a fault leaves a registered frame without its moves (`_moves_meta`).
NEXT_LINE_FAILED = "next_line_failed"


def pre_mint_deadline_refusal(*, service: str, step: str) -> ToolResult:
    """The retryable refusal for pre-mint work that ran past its share of the deadline."""
    return to_tool_result(
        ToolRefusal.service_unavailable(
            service=service,
            detail=f"{step} did not finish within its share of this call's deadline",
            retry_after_s=DEADLINE_RETRY_AFTER_S,
        )
    )


async def load_identity_or_refuse(
    spec_id: str, *, deadline: CallDeadline
) -> dict[str, Any] | ToolResult | None:
    """Read the store for `spec_id` and resolve what the mint call below should send.

    Returns the stored canonical identity document on a store hit, exactly what the mint
    call sends as `definition.identity`; `None` when the store missed but the id should
    still attempt the registry-fallback mint path in `get_data` (a `None` identity drives
    that call to omit the `definition` sidecar); or a refusal `ToolResult` when the
    store itself is unreachable or its held bytes fail their own hash check.

    The read must finish while the current `CallBudget.pre_mint_reserve_s` of `deadline`
    remains; past that it refuses retryably.
    """
    reserve_s = current_call_budget().pre_mint_reserve_s
    try:
        async with asyncio.timeout(deadline.reserving(reserve_s).remaining()):
            stored = await get_store().get(spec_id, schema_version=SCHEMA_VERSION)
    except TimeoutError:
        return pre_mint_deadline_refusal(
            service=_DEFINITION_STORE_SERVICE_NAME, step="reading the stored definition"
        )
    except DefinitionStoreUnavailable:
        return to_tool_result(
            ToolRefusal.service_unavailable(
                service=_DEFINITION_STORE_SERVICE_NAME,
                retry_after_s=_DEFINITION_STORE_RETRY_AFTER_S,
            )
        )
    except IdentityMismatch as exc:
        return to_tool_result(ToolRefusal.capability_unavailable(detail=str(exc)))

    if stored is not None:
        return json.loads(stored.canonical_bytes)
    # No local hit, but apis' own registry may still hold this id: the local store is
    # per-process by default and even its GCS-backed form expires at 30 days, while the
    # upstream registry's rows are never deleted. Only a registry miss too (`spec_not_found`,
    # caught in `get_data`) completes the platform contract's own definition of
    # `definition_not_held`: "held by neither store nor registry".
    return None


async def _persist_definition(
    definition: DefinitionModel, *, deadline: CallDeadline, reserve_s: float
) -> bool:
    """Write a definition apis served to the store, so a later `get_data` call with its id succeeds.

    Called for a mint route's own manifest carrying a `spec_id` different from the one
    this call was made with: a scope override changed the identity, and upstream re-minted
    under a new id. That new id is what the digest hands the model as its frame reference, so
    it has to be resolvable by a later `get_data` call the same way any other id is -- without
    this write, that later call would refuse `definition_not_held` even though apis' own
    registry now holds this id, which is exactly the case the platform contract's
    `definition_not_held` excludes ("held by neither store nor registry"). `verify_write`
    canonicalises and hash-checks `definition.identity` the same way `search/tool.py`'s own
    registration path does, so a corrupt identity is caught rather than trusted forward.

    The write must finish while `reserve_s` of `deadline` remains, so the work after it
    keeps its share. A write that runs past that is abandoned unconfirmed: its worker thread may still land it.

    Returns:
        `True` once the write is confirmed durable. `False` when the definition store itself
        is unreachable, or the write wasn't confirmed in time -- the caller still returns this
        call's own result rather than discarding it: the mint already ran, perhaps for most
        of the call's deadline, and produced a real, immediately usable frame, and refusing
        the whole call now would throw that away for a failure that has nothing to do with
        this request. The caller marks the digest instead, so the model is told the truth
        about reuse rather than nothing at all.

    Raises:
        IdentityMismatch: the manifest's own identity does not hash to the spec_id it claims.
            Not a storage failure, and not one a later call could route around either, so this
            propagates rather than being folded into the `False` case above.
    """
    canonical_bytes = verify_write(dict(definition.identity), definition.spec_id)
    stored = StoredDefinition(
        spec_id=definition.spec_id,
        schema_version=definition.schema_version,
        canonical_bytes=canonical_bytes,
    )
    try:
        async with asyncio.timeout(deadline.reserving(reserve_s).remaining()):
            await get_store().put_many([stored])
    except (DefinitionStoreUnavailable, TimeoutError):
        return False
    return True


def _artifact_title(artifact: ArtifactEntry) -> str:
    """A link title that names the artifact's content once, from its `rendering`."""
    rendering = artifact.rendering
    if statistics := rendering.get("statistics"):
        return f"{statistics} statistics artifact"
    if file_format := rendering.get("format"):
        return f"{file_format} artifact"
    return "artifact"


def _artifact_resource_links(manifest: Manifest) -> list[ResourceLink]:
    """One `ResourceLink` per artifact on `manifest`, from its own `resource_uri`.

    A model reads the link to pull the artifact's download URL when it needs
    one, so neither the result nor the manifest in structured content carries
    one. One link
    per artifact on the narrowed manifest (`_narrowed_to_rendering`): the
    requested rendering and its statistics.
    """
    links = []
    for artifact in manifest.artifacts:
        if artifact.resource_uri is None:
            # Unreachable via `strip_manifest`: `Manifest._attach_artifact_resource_uris`
            # always derives and sets this field once validation succeeds.
            raise AssertionError("artifact.resource_uri is unset after strip_manifest")
        links.append(
            ResourceLink(
                type="resource_link",
                uri=artifact.resource_uri,
                # Stable and unique within one manifest, unlike `title`.
                name=artifact.artifact_digest,
                title=_artifact_title(artifact),
                description=(
                    f"Read for the download URL ({artifact.bytes} bytes). "
                    "The URL does not expire; a GET on it redirects to the bytes."
                ),
                # The media type of the JSON document this link resolves to,
                # not the artifact's own `media_type`.
                mime_type="application/json",
                # `size` would mean the resource JSON's own byte count, not
                # the artifact's `bytes`, so it stays unset.
            )
        )
    return links


async def _fetch_statistics_for_digest(
    manifest: Manifest, *, deadline: CallDeadline
) -> tuple[list[SeriesStatisticsModel] | None, bool]:
    """The `(series_stats, statistics_fetch_failed)` pair `render_get_data_digest` renders from.

    Only fetches when `statistics_needs_fetch(manifest.series_count)` -- a
    count of `0`, past the digest's own cap, or `None` (an old record)
    renders from `manifest.series_count` alone and never touches the
    network. An artifact fetch or Parquet-decode failure degrades to
    `(None, True)`, logged here rather than raised: the mint itself already
    succeeded, and the frame reference `render_get_data_digest` renders
    stays real and usable either way.

    The fetch runs only while `_STATISTICS_FLOOR_S` of `deadline` remains, and
    signing plus GET must end with `_STATISTICS_RESERVE_S` still left; either
    bound degrades the same way a failed fetch does.
    """
    if not statistics_needs_fetch(manifest.series_count):
        return None, False
    assert manifest.series_count is not None  # guaranteed by `statistics_needs_fetch` above
    artifact = find_statistics_artifact(manifest)
    if artifact is None:
        logger.warning(
            "get_data: manifest for %s/%s names series_count=%d but carries no statistics artifact",
            manifest.definition.spec_id,
            manifest.content_version,
            manifest.series_count,
        )
        return None, True
    if (remaining_s := deadline.remaining()) < _STATISTICS_FLOOR_S:
        logger.warning(
            "get_data: skipping the statistics fetch for %s/%s with %.1fs of the call "
            "deadline left",
            manifest.definition.spec_id,
            manifest.content_version,
            remaining_s,
        )
        return None, True
    try:
        series_stats = await fetch_series_statistics(
            subject_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            artifact=artifact,
            expected_series=manifest.series_count,
            continuing=continuing_method(manifest),
            deadline=deadline.reserving(_STATISTICS_RESERVE_S),
        )
    except (
        ResourceError,
        SeriesStatisticsSchemaError,
        httpx2.HTTPError,
        pa.ArrowException,
        ValidationError,
        KeyError,
        TimeoutError,
    ) as exc:
        logger.warning(
            "get_data: could not fetch or decode the statistics artifact for %s/%s: %s",
            manifest.definition.spec_id,
            manifest.content_version,
            exc,
        )
        return None, True
    return series_stats, False


async def _fetch_warning_labels(manifest: Manifest, *, deadline: CallDeadline) -> dict[str, str]:
    """ref -> name for the refs `manifest`'s warnings name (`warning_refs`), read in one
    `data_mcp.upstream.nodes.describe_nodes` call, for `labelled_warnings`.

    The read must end with `_STATISTICS_RESERVE_S` of `deadline` still left. A failed or
    late read is logged and labels nothing, and a ref the graph does not hold or names
    nothing gets no label, so the digest names those refs bare.
    """
    refs = warning_refs(manifest.warnings)
    if not refs:
        return {}
    dcids = {ref: ref.removeprefix(ENTITY_DCID_MARKER) for ref in refs}
    try:
        async with asyncio.timeout(deadline.reserving(_STATISTICS_RESERVE_S).remaining()):
            outcomes = await node_lookup.describe_nodes(list(dcids.values()))
    except (UpstreamError, ValueError, TimeoutError) as exc:
        # `ValueError` covers a body off the wire models (`pydantic.ValidationError`)
        # and one answering other dcids than were asked.
        logger.warning(
            "get_data: could not label the warning refs of %s/%s: %s",
            manifest.definition.spec_id,
            manifest.content_version,
            exc,
        )
        return {}
    labels: dict[str, str] = {}
    for ref, dcid in dcids.items():
        node = outcomes.get(dcid)
        if node is not None and not isinstance(node, NotHeldEntry) and node.label:
            labels[ref] = node.label
    return labels


async def _fetch_cell_labels(
    series_stats: Sequence[SeriesStatisticsModel] | None, *, deadline: CallDeadline
) -> CellLabels:
    """The labels of the cells `series_stats` name: the breakdown cells (`stat_var_<axis>`
    entities), and the place and party cells of their role columns
    (`common.reading.breakdown_labels.entity_role_columns`), read through
    `data_mcp.upstream.nodes.describe_nodes` (`common.reading.breakdown_labels.label_cells`).

    The read waits at most `LABELS_READ_DEADLINE_S` and must end with
    `_LABELS_RENDER_FLOOR_S` of `deadline` still left. A failed or late batch is logged
    and labels none of its cells, so the digest names them by their values.
    """
    cells = [
        (entity.role, entity.ref) for series in series_stats or () for entity in series.entities
    ]

    async def read_nodes(dcids: list[str]) -> list[dict[str, Any]]:
        try:
            outcomes = await node_lookup.describe_nodes(dcids)
        except (ValidationError, ValueError) as exc:
            # `describe_nodes` raises these for an answer the nodes route got wrong.
            raise UpstreamError(status=None, code=None, detail=str(exc)) from exc
        return [
            node.model_dump(mode="json")
            for node in outcomes.values()
            if not isinstance(node, NotHeldEntry)
        ]

    return await label_cells(
        cells,
        read_nodes=read_nodes,
        entity_columns=entity_role_columns(column for column, _ in cells),
        # The call's deadline runs on its own clock: the time it leaves is measured now
        # and added to the loop's.
        deadline_at=asyncio.get_running_loop().time()
        + min(LABELS_READ_DEADLINE_S, deadline.reserving(_LABELS_RENDER_FLOOR_S).remaining()),
        expected=(UpstreamError,),
    )


def _mint_json_or_refusal(response: httpx2.Response) -> dict[str, Any] | ToolResult:
    """The mint response's parsed JSON body, or the refusal for one that does not parse."""
    try:
        return response.json()
    except ValueError as exc:
        # `httpx2.Response.json()` raises `json.JSONDecodeError` for malformed JSON and
        # `UnicodeDecodeError` for a body that is invalid UTF-8. Both are `ValueError`
        # subclasses and neither subclasses the other, so catching `ValueError` covers both.
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=f"the mint response body could not be parsed as JSON: {exc}"
            )
        )


async def _mint_payload_or_refusal(
    response: httpx2.Response,
    *,
    client: UpstreamClient,
    settings: Settings,
    deadline: CallDeadline,
    on_poll: OnPoll | None = None,
    raise_upstream_error: bool = False,
) -> tuple[dict[str, Any], OperationPollNote | None] | ToolResult:
    """The mint route's manifest payload, resolving a 202 operation to completion first.

    The mint POST answers 200 with the manifest directly for a request within
    apis' own sync budget, or 202 with an operation envelope once that budget
    is crossed (`datasets_api.operations.submit`). This is the one place that tells
    the two apart: a 200 body is returned as-is; a 202 body is handed to
    `data_mcp.upstream.operations.resolve_operation_response`, which polls the named
    operation to `done` (or refuses) within what remains of the call's `deadline`.
    A mint POST that ran long leaves the poll correspondingly less.

    Args:
        response: The mint POST's own response.
        client: The same upstream client the mint POST itself used.
        settings: This service's own settings.
        deadline: The `get_data` call's deadline.
        on_poll: Forwarded to `resolve_operation_response` unchanged; `None` for
            an ordinary 200 mint, which never polls at all.

    Returns:
        `(manifest_payload, operation_poll_note)` on success -- `operation_poll_note`
        is `None` for an ordinary 200 mint, and set for a mint that had to be polled,
        for `_finish_mint_response` to forward into the digest. A refusal
        `ToolResult` for a non-JSON body or an unresolved/failed operation.
    """
    payload = _mint_json_or_refusal(response)
    if isinstance(payload, ToolResult):
        return payload
    if response.status_code != 202:
        return payload, None
    resolved = await resolve_operation_response(
        client=client,
        submit_payload=payload,
        deadline=deadline,
        poll_interval_s=settings.operation_poll_interval_s,
        on_poll=on_poll,
        raise_upstream_error=raise_upstream_error,
    )
    if isinstance(resolved, ToolResult):
        return resolved
    return resolved.manifest_payload, OperationPollNote(
        operation_id=resolved.operation_id,
        poll_attempts=resolved.poll_attempts,
        elapsed_s=resolved.elapsed_s,
    )


async def _finish_mint_response(
    payload: Mapping[str, Any],
    *,
    requested_spec_id: str,
    options: Mapping[str, Any],
    scope: Mapping[str, Any],
    entity_labels: Mapping[str, str],
    dropped_roles: Sequence[str],
    settings: Settings,
    deadline: CallDeadline,
    asked_for_kinds: bool = False,
    operation_poll: OperationPollNote | None = None,
    breakdown: BreakdownLevel | None = None,
) -> ToolResult:
    """Turn a mint route's manifest payload into the tool's result, or a refusal.

    A manifest that no longer matches this service's own model (schema drift) would
    otherwise raise straight out of
    `get_data`. fastmcp's own dispatch loop re-raises a bare `pydantic.ValidationError`
    unwrapped rather than folding it into a `ToolError`, so an unguarded failure here
    escapes as a raw exception carrying none of this module's refusal fields, after a
    non-retryable mint, and perhaps an operation poll, that spent most of the call's
    deadline.

    When the manifest's own `spec_id` differs from `requested_spec_id`, this call re-minted
    under a new identity; see `_persist_definition` for why that new definition gets
    written to the store here, and what happens when the write itself fails.

    Once the manifest itself validates, it is narrowed to the requested rendering
    (`_narrowed_to_rendering`), and `materialise_and_register` registers the frame in
    the shared materialisation store under the frame reference this digest hands the
    model (`common.materialisation.frame_name.frame_ref_for`): for a default mint the version's
    canonical frame, read off the snapshot route, and otherwise the artifact whose
    rendering equals `options`. A frame minted with `options.columns` or
    `options.groupby` has a `content_version` of its own, and the manifest keeps
    apis' pair, which its artifacts are read under. A failed fetch or an unconfirmed
    store write degrades this call's own digest rather than refusing it (see
    `render_get_data_digest`'s `degraded_frame`), and `materialise_and_register` writes
    its mint record at the end of the call. A call asking for the kinds whose frame's
    columns were never read refuses `service_unavailable` with a wait; an unusable
    artifact or manifest refuses.

    Args:
        payload: The mint route's own manifest payload -- either an ordinary 200
            response's body, or the manifest `_mint_payload_or_refusal` polled out of
            a 202 operation.
        requested_spec_id: The `spec_id` this call's own request carried, to detect a re-mint.
        options: The mint request's `options`, which name the artifact the frame is
            read from and, through `options.columns` and `options.groupby`, its frame
            reference. An `enrichment: "default"` request is read as the columns apis
            resolved it to (`data_mcp.frames.register.resolved_options`), and its mint
            record keeps those.
        scope: The mint request's `scope`, kept with `options` in the frame's mint
            record (`common.materialisation.records.mint_record.MintRecord`).
        entity_labels: dcid -> name, forwarded to the digest renderer.
        dropped_roles: Roles silently left unbound, forwarded to the digest
            renderer.
        settings: This service's own settings, threaded to `materialise_and_register` for
            its row-count ceiling and fetch wall-clock budget.
        deadline: The `get_data` call's deadline, which cuts the re-mint persist's, the
            frame fetch's, the statistics fetch's and the description read's budgets.
        asked_for_kinds: Whether the call asked for the party kinds, by `place_types` or
            `without_party_totals`, passed to `materialise_and_register`, which refuses
            `upstream_response_unusable` a frame holding a flow party role column without
            its kind column: a flow frame without kinds would serve every party total
            beside its parties.
        operation_poll: Set when `payload` was resolved from a 202 operation rather
            than an ordinary 200 mint. Forwarded to the digest renderer.
        breakdown: The code system and level this mint summed within, forwarded to
            the digest renderer.

    Returns:
        A successful `ToolResult`, or a refusal `ToolResult` when the response cannot
        be turned into one. The successful result's text is the digest, and its `_meta`
        names the frame's moves when the frame registered (`_moves_meta`), which the
        combined server renders as the digest's `Next:` line. Its structured content is the
        stripped manifest with the frame's reference as `frame_ref`, the frame's
        `role_keys` and `stat_var_count` whenever `materialise_and_register` read or
        parsed the frame, and `summed_stat_var_count` and `summed_stat_var_label`
        (`data_mcp.get_data.digest.summed_family`).
    """
    try:
        manifest = strip_manifest(payload)
    except ValidationError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail="the mint response did not match the manifest shape this service "
                f"expects: {render_validation_errors_without_input(exc, Manifest)}"
            )
        )
    options = resolved_options(options, manifest=manifest)
    manifest = _narrowed_to_rendering(manifest, options=options)

    remint_persist_failed = False
    if manifest.definition.spec_id != requested_spec_id:
        try:
            persisted = await _persist_definition(
                manifest.definition,
                deadline=deadline,
                reserve_s=current_call_budget().post_mint_reserve_s,
            )
        except IdentityMismatch as exc:
            return to_tool_result(ToolRefusal.capability_unavailable(detail=str(exc)))
        remint_persist_failed = not persisted

    outcome = await materialise_and_register(
        manifest=manifest,
        settings=settings,
        writer=current_writer(),
        options=options,
        scope=scope,
        deadline=deadline,
        kinds_asked=asked_for_kinds,
    )
    if outcome.status == "refused":
        assert outcome.refusal is not None
        return to_tool_result(outcome.refusal)
    frame_ref = outcome.frame_ref
    assert frame_ref is not None  # set on every outcome but a refusal

    # apis' pair, not `frame_ref`, keys the description: a frame minted with
    # `options.columns`, `options.groupby` or `options.without_party_totals` is held
    # under a pair of its own that apis never stored.
    (series_stats, statistics_fetch_failed), description, warning_labels = await asyncio.gather(
        _fetch_statistics_for_digest(manifest, deadline=deadline),
        fetch_version_description(
            spec_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            deadline=deadline.reserving(_STATISTICS_RESERVE_S),
        ),
        _fetch_warning_labels(manifest, deadline=deadline),
    )
    summed = summed_family(
        manifest,
        frame_summed=outcome.family_summed,
        series_stats=series_stats,
        description=description,
    )
    # The digest and the returned manifest carry the same labelled warning messages.
    manifest = manifest.model_copy(
        update={"warnings": labelled_warnings(manifest.warnings, warning_labels)}
    )
    render = functools.partial(
        render_get_data_digest,
        manifest=manifest,
        frame_ref=frame_ref,
        entity_labels=entity_labels,
        dropped_roles=dropped_roles,
        remint_persist_failed=remint_persist_failed,
        degraded_frame=outcome if outcome.status == "degraded" else None,
        series_stats=series_stats,
        statistics_fetch_failed=statistics_fetch_failed,
        operation_poll=operation_poll,
        breakdown=breakdown,
        description=description,
        summed=summed,
    )
    # Only a registered frame gets moves: a degraded one is not confirmed held, and on a
    # `"fetch"` or `"store_unchecked"` degrade its columns were never read, which the
    # moves are built from. When a server renders the line, the moves go to it before the
    # cell labels are read, with the digest as it stands before them, so Jev ranks the
    # moves during the read (`common.moves.rules.MovesTaker`). A digest that cannot render
    # hands over no moves; the render below refuses the call.
    meta: dict[str, Any] | None = None
    label_free: str | None = None
    if outcome.status == "registered":
        taker = moves_taker()
        if taker is not None:
            with contextlib.suppress(ValueError):
                label_free = render()
        meta = _moves_meta(manifest, frame_ref, digest=label_free)
        if taker is not None and meta is not None and label_free is not None:
            await taker.take(meta)
    cell_labels = await _fetch_cell_labels(series_stats, deadline=deadline)
    if label_free is not None and not cell_labels.labels:
        # No cell was labelled, so the label-free render is the digest.
        content = label_free
    else:
        try:
            content = render(cell_labels=cell_labels)
        except ValueError as exc:
            return to_tool_result(ToolRefusal.upstream_response_unusable(detail=str(exc)))
    # The harness reads the stripped manifest and the frame's role keys and StatVar
    # count from structured content. The combined server drops structured content from
    # a successful result, so the digest must stand alone for an outside model.
    # A long `trace.resolved_stat_vars` is left out, so the result's size does not
    # grow with the family's (`data_mcp.frames.stat_var_list`).
    structured_content = without_long_stat_var_list(manifest.model_dump(mode="json"))
    # The frame's reference sits beside the manifest: the manifest's own pair names
    # apis' materialisation, which the statistics artifact is read under, and
    # this one names the frame the store holds for this rendering.
    structured_content["frame_ref"] = frame_ref.model_dump(mode="json")
    if outcome.role_keys is not None:
        # The frame's own role columns and distinct StatVar count sit beside the
        # manifest, which is apis' document; these come from the frame this call
        # read. The harness binds a plan's role columns to the first and bounds each
        # later step's declared StatVar count by the second (`harness.pipeline.surface.frame_columns`).
        structured_content["role_keys"] = list(outcome.role_keys)
        structured_content["stat_var_count"] = outcome.stat_var_count
    structured_content["summed_stat_var_count"] = None if summed is None else summed.count
    structured_content["summed_stat_var_label"] = None if summed is None else summed.label
    # The name of each place this call's scope resolved, by dcid, which the
    # harness labels a card's places by where its Search block names none
    # (`harness.cards.units.card.unit_card`).
    structured_content["entity_labels"] = dict(entity_labels)
    return ToolResult(
        # The digest text stays first, so `text_of(result)` -- which reads
        # `content[0]` -- keeps working; the resource links follow it.
        content=[TextContent(type="text", text=content), *_artifact_resource_links(manifest)],
        structured_content=structured_content,
        is_error=False,
        meta=meta,
    )


def _moves_meta(
    manifest: Manifest, frame_ref: FrameRef, *, digest: str | None
) -> dict[str, Any] | None:
    """The `_meta` entry naming the moves of the registered frame held under `frame_ref`
    (`common.moves.rules.moves_meta`), which the combined server renders as the digest's
    `Next:` line, with `digest`, the label-free digest Jev reads, or `None`. The moves
    come from the manifest's row count and the move facts dfo-apis states over the
    frame (`Manifest.move_facts`). apis states the facts of each file it links, and a
    mint response lists the file of the rendering it resolved, so they describe the
    rendering this call read, which a pair derived for `options.columns`,
    `options.groupby` or `without_party_totals` names.

    The moves are advice on a call that already succeeded, so a fault while building
    them gives no entry and one `NEXT_LINE_FAILED` warning, and the call answers as it
    would without one."""
    try:
        return moves_meta(
            FrameFacts(
                frame_ref=frame_ref, rows=manifest.coverage.rows, move_facts=manifest.move_facts
            ),
            digest=digest,
        )
    except Exception as exc:
        _log_next_line_failed(frame_ref, exc)
        return None


def _log_next_line_failed(frame_ref: FrameRef, exc: Exception) -> None:
    logger.warning(
        NEXT_LINE_FAILED,
        extra={
            JSON_FIELDS: {
                "spec_id": frame_ref.spec_id,
                "content_version": frame_ref.content_version,
                "error": type(exc).__name__,
            }
        },
        exc_info=exc,
    )


def _narrowed_to_rendering(manifest: Manifest, *, options: Mapping[str, Any]) -> Manifest:
    """`manifest` listing only the artifact of the requested rendering
    (`data_mcp.frames.register.select_requested_artifact`), and the statistics artifact.

    apis answers a mint with one data rendering, the one it resolved for the request,
    beside the statistics, so the narrowed list holds the same artifacts unless the
    rendering apis resolved differs from `options`. The resource links and the harness's
    freshness date (`harness.cards.frames.provenance.data_artifact`) read the narrowed list, and so
    does the frame fetch of a mint with columns or a groupby. A manifest without the
    requested rendering keeps only its statistics, and `materialise_and_register`
    refuses such a mint before it reads the store. A default mint's frame is the
    version's canonical frame, which the snapshot route lists and no mint response
    does.

    A file apis linked after a failed graph metadata read is listed under its
    incomplete rendering, and the narrowed manifest carries an
    `INCOMPLETE_METADATA_WARNING` for it.
    """
    statistics = find_statistics_artifact(manifest)
    requested = select_requested_artifact(manifest, options=options)
    artifacts = [a for a in manifest.artifacts if a is requested or a is statistics]
    warnings = list(manifest.warnings)
    if requested is not None and is_incomplete_rendering(requested.rendering):
        # First, so the digest's warning cap keeps it before apis' other warnings.
        warnings.insert(0, _incomplete_metadata_warning())
    return manifest.model_copy(update={"artifacts": artifacts, "warnings": warnings})


# The code of the warning `get_data` adds when the file it read is one apis rendered after
# a failed graph metadata read (`data_mcp.frames.register.is_incomplete_rendering`).
INCOMPLETE_METADATA_WARNING = "metadata_incomplete"


def _incomplete_metadata_warning() -> WarningModel:
    """The `INCOMPLETE_METADATA_WARNING` for a frame read from an incomplete file."""
    return WarningModel(
        code=INCOMPLETE_METADATA_WARNING,
        severity="warn",
        message="dfo-apis could not read the graph when it rendered this file, so some "
        "labels or place types in the frame may be missing. A later get_data call reads "
        "a complete file once dfo-apis renders one.",
    )


async def _post_mint(
    client: UpstreamClient,
    request_body: Mapping[str, Any],
    *,
    spec_id: str,
    settings: Settings,
    deadline: CallDeadline,
    admission: Admission = None,
    on_sent: Callable[[], None] | None = None,
) -> httpx2.Response | ToolResult:
    """POST one mint request inside what `deadline` leaves it (`_send_mint`), unless
    this process already holds a POST of the same request open. A refusal comes back
    as its `ToolResult`.

    Within one apis instance, two identical mints in flight share one build (apis
    `RebuildFlights`), but each still holds an apis work seat while it waits, and two
    instances build it twice, so no call posts while a POST of the same request is
    open. A foreground harness call is the exception (`_open_post_for`). A background call answers
    at once with `background_result` outcome `"joined"`, sending nothing: the open
    POST mints the frame. A foreground call joins the open POST (`_joined_outcome`)
    and takes how it ends as its own: apis' response, the POST's refusal, or the
    `UpstreamError` it raised, which is raised here. An outside call that joins counts
    among the calls waiting for a mint slot (`MintLedger.joining`), since it holds one of
    the combined server's in-flight slots as they do, and refuses
    `mint_rejoinable` at once when `settings.external_mint_waiters` calls wait. When that POST was never
    written out (`on_sent`), or apis declined it as a background mint, apis started
    nothing, and the call posts its own. The harness posts a card's mints
    in the background before the user approves it (`harness.pipeline.early_mint`), and the run
    then asks for the same frames in the foreground.

    An outside call takes its slot in `_mint_ledger` first (`_admit_external_mint`),
    waiting for one when every slot is held, and registers its POST only once admitted,
    so no other call joins a POST that may never be sent. A POST of the same request
    that opens during the wait ends the wait, and the call joins it.

    The POST runs in a task of its own (`_OpenPost`) with the call's context, so apis
    sees the caller that sent it, and this call waits on it like any call that joins
    it: until what `deadline` leaves before `post_mint_reserve_s`. A POST that has
    not answered by then refuses by its state as the call leaves
    (`_OpenPost.left_unanswered`): `mint_rejoinable` while another call waits on it
    and it runs on, else `mint_unanswered`, or `mint_not_sent` when its body's write
    had not begun, the refusal `_send_mint` gives a POST cut before its write.

    A call that began before `aclose_mints` closed the open POSTs sends none after
    it, and neither does a call that starts after it before data-mcp's lifespan
    starts again (`reopen_mints`, `_admit_external_mint`): each refuses
    `mint_not_sent`, as the sender of a POST closed unwritten does.

    Every POST is held open per process, in `_open_mint_posts`, from before it is
    sent until it ends, answered, failed or cancelled, and only that POST removes
    its entry. The dedupe therefore holds across every call this process serves,
    the harness's in-process calls and the combined server's alike, and two
    processes can still mint the same request twice.

    Raises:
        UpstreamError: from this call's POST, or from the open POST it joined.
    """
    request_key = json.dumps(request_body, sort_keys=True)
    drains_at_start = _mint_drains
    outside = not current_call_budget().waits_out_sync_mint
    joins_outside = outside or admission is not None
    # One slot wait for the whole call, so a re-admission after a joined POST that
    # was never sent waits only what is left of it.
    slot_wait_ends = deadline.clock() + _MINT_SLOT_WAIT_S
    while True:
        while (open_post := _open_post_for(request_key, joins_outside=joins_outside)) is not None:
            if admission is not None:
                return background_result(spec_id=spec_id, outcome="joined")
            seat = (
                _mint_ledger.joining(max_waiting=settings.external_mint_waiters)
                if outside
                else contextlib.nullcontext(True)
            )
            with seat as seated:
                if not seated:
                    return to_tool_result(
                        ToolRefusal.mint_rejoinable(
                            spec_id=spec_id, waited_s=0.0, retry_after_s=DEADLINE_RETRY_AFTER_S
                        )
                    )
                joined = await _joined_outcome(open_post, spec_id=spec_id, deadline=deadline)
            if isinstance(joined, UpstreamError):
                raise joined
            if joined is not None:
                return to_tool_result(joined) if isinstance(joined, ToolRefusal) else joined
        held = await _admit_external_mint(
            request_key=request_key,
            spec_id=spec_id,
            settings=settings,
            deadline=deadline,
            slot_wait_ends=slot_wait_ends,
        )
        if _mint_drains != drains_at_start:
            # `aclose_mints` closed the POSTs while this call waited on one or for a
            # slot, and a POST sent now would outlive the drain.
            if isinstance(held, HeldMint):
                _mint_ledger.release(held)
            held = ToolRefusal.mint_not_sent(spec_id=spec_id, retry_after_s=DEADLINE_RETRY_AFTER_S)
            break
        if _open_post_for(request_key, joins_outside=joins_outside) is None:
            break
        # A POST of this request opened while the call waited for a slot: join it.
        # `held` is None here. `admit_within` returns a slot or a refusal only from a
        # pass that found no such POST open (`join_open`), and no await separates that
        # pass from this check, so no POST can have opened since.
    if isinstance(held, ToolRefusal):
        return to_tool_result(held)
    post_key = (outside, request_key)
    written = _WrittenOut(on_sent=on_sent, held=held, clock=deadline.clock)

    async def send() -> _MintOutcome:
        try:
            return await _send_mint(
                client,
                request_body,
                held=held,
                spec_id=spec_id,
                deadline=deadline,
                admission=admission,
                written=written,
            )
        except UpstreamError as exc:
            return exc

    budget = current_call_budget()
    post = _OpenPost(
        task=asyncio.create_task(send(), context=contextvars.copy_context()),
        written=written,
        held=held,
        started_at=deadline.clock(),
        waits_out_sync_mint=budget.waits_out_sync_mint,
    )
    post.task.add_done_callback(
        functools.partial(_post_ended, post_key=post_key, written=written, held=held)
    )
    _open_mint_posts[post_key] = post
    _mint_ledger.wake_waiters()
    await post.wait(deadline.reserving(budget.post_mint_reserve_s).remaining())
    if not post.task.done() or post.task.cancelled():
        now = deadline.clock()
        return to_tool_result(
            post.left_unanswered(spec_id=spec_id, waited_s=now - post.started_at, now=now)
        )
    sent = post.task.result()
    if isinstance(sent, UpstreamError):
        raise sent
    return to_tool_result(sent) if isinstance(sent, ToolRefusal) else sent


def _post_ended(
    task: asyncio.Task[_MintOutcome],
    *,
    post_key: tuple[bool, str],
    written: _WrittenOut,
    held: HeldMint | None,
) -> None:
    """Remove the ended POST `task` sends from `_open_mint_posts`.

    `held` is freed again when nothing was sent: `_send_mint` frees it on every such
    path, but a POST closed before its task first ran never reached `_send_mint`, and
    `MintLedger.release` leaves a freed slot alone.
    """
    del _open_mint_posts[post_key]
    if not written.sent and held is not None:
        _mint_ledger.release(held)


async def _joined_outcome(
    open_post: _OpenPost, *, spec_id: str, deadline: CallDeadline
) -> _MintOutcome | None:
    """How `open_post` ended, for a foreground call that joined it, or `None` when
    apis started nothing for it, which leaves the call to post its own: the POST was
    never written out (too little of its own deadline, no ID token, a connection that
    failed first), or apis declined it as a background mint. A POST is registered only
    once it holds its ledger slot (`_post_mint`), so no ledger refusal reaches a joiner.

    The call waits while `deadline` leaves more than `post_mint_reserve_s`, the most
    its own POST could have waited (`_OpenPost.wait`). A POST that has not answered by
    then, or one that ended cancelled after it was sent, refuses by its state as the
    call leaves (`_OpenPost.left_unanswered`): `mint_rejoinable` while another call
    waits on it, and `mint_unanswered` for the ledger's window once this call, its last
    waiter, closed it after its write, as its sender would.
    """
    budget = current_call_budget()
    joined_at = deadline.clock()
    await open_post.wait(deadline.reserving(budget.post_mint_reserve_s).remaining())
    task = open_post.task
    if task.done() and not open_post.written.sent:
        return None
    if task.done() and not task.cancelled() and task.exception() is None:
        outcome = task.result()
        if (
            isinstance(outcome, UpstreamError)
            and outcome.extensions.get(CONSTRAINT_ID_KEY) == BACKGROUND_DECLINED
        ):
            return None
        return outcome
    now = deadline.clock()
    return open_post.left_unanswered(spec_id=spec_id, waited_s=now - joined_at, now=now)


class _WrittenOut:
    """Whether a mint POST's body may have reached apis, its write begun
    (`UpstreamClient.request`'s `on_sent`), the one fact that decides what an
    unanswered POST leaves behind (`_send_mint`). `mark` is the POST's `on_sent`: it
    restamps the POST's ledger slot `held` to that moment (`MintLedger.written`) and
    passes the event on to the caller's own `on_sent`."""

    def __init__(
        self,
        *,
        on_sent: Callable[[], None] | None,
        held: HeldMint | None,
        clock: Callable[[], float],
    ) -> None:
        self.sent = False
        self._on_sent = on_sent
        self._held = held
        self._clock = clock

    def mark(self) -> None:
        self.sent = True
        if self._held is not None:
            _mint_ledger.written(self._held, now=self._clock())
        if self._on_sent is not None:
            self._on_sent()


def _too_little_time(timeout_s: float) -> ToolRefusal:
    """The refusal of a mint the call's deadline leaves `timeout_s` for, below the
    budget's `min_mint_timeout_s`."""
    return ToolRefusal.service_unavailable(
        service="dfo-apis",
        detail=f"only {max(timeout_s, 0.0):.0f}s of this call's deadline remained for "
        "the mint, too little to start it; nothing was sent",
        retry_after_s=DEADLINE_RETRY_AFTER_S,
    )


async def _admit_external_mint(
    *,
    request_key: str,
    spec_id: str,
    settings: Settings,
    deadline: CallDeadline,
    slot_wait_ends: float,
) -> HeldMint | ToolRefusal | None:
    """A slot in `_mint_ledger` for a mint POST of `request_key`, the ledger's refusal,
    or `None` under a budget that waits out apis' synchronous mint, which the ledger
    does not count.

    While `aclose_mints` has closed the mints, every call refuses `mint_not_sent` at
    once, since the upstream client closes after the drain (`reopen_mints`).

    With every slot held the call waits for one (`MintLedger.admit_within`) until
    `slot_wait_ends` on `deadline`'s clock, the end of the call's one
    `_MINT_SLOT_WAIT_S`, and never so long that the POST would get less than
    `min_mint_timeout_s` plus `_MINT_WAIT_MARGIN_S`. A call whose deadline already
    leaves the POST less refuses without waiting. At most
    `settings.external_mint_waiters` calls wait at once, and a call behind them refuses
    at once: each waiting call holds one of the combined server's in-flight slots
    (`harness.settings.Settings.combined_mcp_max_in_flight`), which other tools need.
    """
    if _mints_closed:
        return ToolRefusal.mint_not_sent(spec_id=spec_id, retry_after_s=DEADLINE_RETRY_AFTER_S)
    budget = current_call_budget()
    if budget.waits_out_sync_mint:
        return None
    mint_deadline = deadline.reserving(budget.post_mint_reserve_s)
    timeout_s = min(budget.mint_timeout_s, mint_deadline.remaining())
    if timeout_s < budget.min_mint_timeout_s:
        return _too_little_time(timeout_s)
    return await _mint_ledger.admit_within(
        request_key=request_key,
        spec_id=spec_id,
        answer_by=mint_deadline.expires_at,
        limit=settings.external_mint_concurrency,
        max_waiting=settings.external_mint_waiters,
        wait_s=max(
            0.0,
            min(
                slot_wait_ends - deadline.clock(),
                timeout_s - budget.min_mint_timeout_s - _MINT_WAIT_MARGIN_S,
            ),
        ),
        clock=deadline.clock,
        join_open=lambda: _open_post_for(request_key, joins_outside=True) is not None,
    )


async def _send_mint(
    client: UpstreamClient,
    request_body: Mapping[str, Any],
    *,
    held: HeldMint | None,
    spec_id: str,
    deadline: CallDeadline,
    admission: Admission,
    written: _WrittenOut,
) -> httpx2.Response | ToolRefusal:
    """POST one mint request inside what `deadline` leaves it. `held` is its slot in
    `_mint_ledger` (`_admit_external_mint`), or `None` for a mint the ledger does not
    count. `written` learns when the request body has been written out
    (`UpstreamClient.request`'s `on_sent`).

    A `"background"` `admission` sends `MINT_ADMISSION_HEADER` on the POST
    (`data_mcp.get_data.admission`), so apis admits the mint only while it has room.

    The current `CallBudget` sizes it. With less than `min_mint_timeout_s` left of
    `deadline` before `post_mint_reserve_s`, this frees `held` and refuses without
    sending. An apis ID token that cannot be minted refuses `service_unavailable` the
    same way. Otherwise the POST gets `mint_timeout_s` from now, its own bound, which
    `held.answer_by` takes: the calls that wait on it (`_OpenPost`) each stop at their
    own deadline, and the POST runs on while any of them waits.

    Whether the body was written out decides the rest:

    - Not written out, the body's write never begun (a refused or timed-out connection,
      a pool timeout, or a call cancelled first): apis received nothing, so `held` is
      freed at once, and an `UpstreamTransportError` refuses `mint_not_sent` with
      `DEADLINE_RETRY_AFTER_S`.
    - Written out with no answer, the body's write begun (a write cancelled or timed
      out before it reported complete, a read timeout at `mint_timeout_s`, a
      connection that broke before the answer, or a POST closed once no call waited
      on it): apis does not cancel a mint whose client went away,
      so `held` is marked ended (`MintLedger.post_ended`) and stays held until apis
      would have stopped running the mint, and an `UpstreamTransportError` refuses
      `mint_unanswered` with the time left in that window, at least
      `DEADLINE_RETRY_AFTER_S`.
    - Answered, by a frame or by an error: `held` is freed.

    Not retried: a timed-out mint upstream refuses cancellation, so a second POST
    could start the same work twice.

    Raises:
        UpstreamError: any other mint failure, left to the caller's own mapping.
    """
    budget = current_call_budget()
    mint_deadline = deadline.reserving(budget.post_mint_reserve_s)
    timeout_s = min(budget.mint_timeout_s, mint_deadline.remaining())
    if timeout_s < budget.min_mint_timeout_s:
        if held is not None:
            _mint_ledger.release(held)
        return _too_little_time(timeout_s)
    started_at = deadline.clock()
    post_deadline = CallDeadline.after(budget.mint_timeout_s, clock=deadline.clock)
    if held is not None:
        held.answer_by = post_deadline.expires_at
    try:
        response = await client.request(
            "POST",
            "/api/datasets",
            route="/api/datasets",
            json=request_body,
            retry=False,
            timeout=budget.mint_timeout_s,
            deadline=post_deadline,
            headers=admission_headers(admission),
            on_sent=written.mark,
        )
    except UpstreamAuthUnavailable as exc:
        return ToolRefusal.service_unavailable(
            service="dfo-apis",
            detail=f"{exc.detail}; nothing was sent",
            retry_after_s=DEADLINE_RETRY_AFTER_S,
        )
    except UpstreamTransportError:
        if not written.sent:
            return ToolRefusal.mint_not_sent(spec_id=spec_id, retry_after_s=DEADLINE_RETRY_AFTER_S)
        now = deadline.clock()
        return ToolRefusal.mint_unanswered(
            spec_id=spec_id,
            elapsed_s=now - started_at,
            retry_after_s=_unanswered_retry_after_s(held, now=now),
            waits_out_sync_mint=budget.waits_out_sync_mint,
        )
    except UpstreamError:
        if held is not None:
            _mint_ledger.answered(held)
        raise
    else:
        if held is not None:
            _mint_ledger.answered(held)
    finally:
        # Every path that got no answer ends here with `held` still in the ledger: free
        # it when apis received nothing, and keep it for its window otherwise.
        if held is not None:
            if written.sent:
                _mint_ledger.post_ended(held)
            else:
                _mint_ledger.release(held)
    return response


async def attempt_mint(
    *,
    client: UpstreamClient,
    spec_id: str,
    identity: Mapping[str, Any] | None,
    wire_scope: Mapping[str, Any],
    stat_vars: StatVarsReading,
    breakdown: Breakdown | None,
    place_types: bool,
    without_party_totals: bool,
    entity_labels: Mapping[str, str],
    dropped_roles: Sequence[str],
    settings: Settings,
    deadline: CallDeadline,
    on_poll: OnPoll | None = None,
    admission: Admission = None,
    on_sent: Callable[[], None] | None = None,
) -> ToolResult:
    """POST the `spec_id` mint and turn the result into this tool's response.

    A background `admission` goes to the mint POST alone (`_post_mint`), and the
    mint ends on apis' answer to it, with `background_result`, with no poll and
    no frame read, or at once, outcome `"joined"`, when a POST of the same request
    is already open. A background mint apis declines refuses with the decline named in its
    `fix` (`data_mcp.get_data.admission.declined_in_background`). `on_sent` hears each
    mint POST written out.

    `identity` is the stored definition's, sent in the `definition` sidecar, or `None` on
    the registry-fallback path, where the request omits the sidecar and a `spec_not_found`
    refusal completes `definition_not_held`.
    `stat_vars="sum"` adds `_SUM_STAT_VARS_GROUPBY` to the request's options. The sum
    sits outside the spec's identity: the manifest keeps `spec_id`, and apis mints
    the summed frame its own `content_version` whenever more than one StatVar
    contributed rows, so the summed and separate frames never share a frame reference.
    With one contributor the two frames are the same bytes under one `content_version`.
    A `breakdown` adds its own `Breakdown.groupby` instead, which sums the StatVars
    within each code at the breakdown's level.
    `place_types` sends `options.enrichment: "default"`. apis adds the enrichment the
    version's own role columns take to the default columns, and the frame is named by
    the columns it resolved to (`data_mcp.frames.register.resolved_options`), a
    `content_version` of its own when there are any (`common.materialisation.frame_name.frame_ref_for`).
    `without_party_totals` asks for the kinds alone (`KIND_COLUMNS`) when `place_types` is
    not set, and sends `options.without_party_totals`. apis cuts the group totals of only
    the party roles the identity it serves leaves open, those whose axis it binds no entity
    on (`common.materialisation.frame_name.WITHOUT_PARTY_TOTALS`), and mints the frame that
    remains a version of its own, which the manifest's pair names and its trace lists the
    totals left out of (`party_totals_left_out`). A spec that binds no flow side, such as a
    total across every provider and recipient, leaves both sides open and still mints every
    party of the table: the cut applies to both, and the kinds let an analysis leave out by
    kind the totals a side keeps. On a table with no provider or recipient column apis
    serves the same rows, and the kinds and the cut in the rendering name a frame of its own. A call that sets
    either option asks for the kinds, and a frame that holds a flow party role column without
    its kind column is refused (`data_mcp.frames.register.materialise_and_register`), since a
    flow frame without kinds would let a sum count party totals beside their parties.
    """
    mint_input: dict[str, Any] = {
        "kind": "spec_id",
        "spec_id": spec_id,
        "scope": dict(wire_scope),
    }
    if identity is not None:
        # Sent whenever the definition is held; omitted on the registry-fallback path so
        # `mint_spec_id` is free to serve straight from its own registry on a hit.
        mint_input["definition"] = {
            "schema_version": SCHEMA_VERSION,
            "spec_id": spec_id,
            "identity": identity,
        }

    options: dict[str, Any] = dict(DEFAULT_MINT_OPTIONS)
    if breakdown is not None:
        options["groupby"] = breakdown.groupby()
    elif stat_vars == "sum":
        options["groupby"] = _SUM_STAT_VARS_GROUPBY
    # Either option asks for the kinds, and the response is refused without them.
    if place_types:
        options[ENRICHMENT] = DEFAULT_ENRICHMENT
    elif without_party_totals:
        options["columns"] = list(KIND_COLUMNS)
    if without_party_totals:
        options[WITHOUT_PARTY_TOTALS] = True
    request_body = {
        "schema_version": SCHEMA_VERSION,
        "input": mint_input,
        "options": options,
    }

    def minted(result: ToolResult) -> ToolResult:
        """A `default_facet_undefined` refusal, from the mint or its poll, naming the
        spec_id and places this call was minting. The cause and retry flag stay apis'."""
        refused = result.structured_content or {}
        if refused.get("code") != ToolErrorCode.DEFAULT_FACET_UNDEFINED.value:
            return result
        entities = wire_scope.get("entities", (identity or {}).get("entities") or {})
        return to_tool_result(
            ToolRefusal.default_facet_undefined(
                issues=facet_issues_from(refused["fix"]),
                detail=refused["fix"]["detail"],
                retryable=refused["fix"]["retryable"],
                spec_id=spec_id,
                entities=entities,
                places=_places_named(
                    [ref for refs in entities.values() for ref in refs], entity_labels
                ),
                capability_version=refused.get("capability_version"),
            )
        )

    try:
        posted = await _post_mint(
            client,
            request_body,
            spec_id=spec_id,
            settings=settings,
            deadline=deadline,
            admission=admission,
            on_sent=on_sent,
        )
        if isinstance(posted, ToolResult):
            return posted
        if admission is not None:
            # A background caller needs only the mint started, so it neither polls nor reads a frame.
            outcome = "queued" if posted.status_code == HTTPStatus.ACCEPTED else "minted"
            return background_result(spec_id=spec_id, outcome=outcome)
        resolved = await _mint_payload_or_refusal(
            posted,
            client=client,
            settings=settings,
            deadline=deadline,
            on_poll=on_poll,
            raise_upstream_error=True,
        )
    except UpstreamError as exc:
        if identity is None and exc.code == "spec_not_found":
            # The sidecar-free registry-fallback request above just missed
            # apis' own registry too: `mint_spec_id` raises exactly this
            # code in that case, and the platform contract's
            # `definition_not_held` -- "held by neither store nor registry"
            # -- is what this completes.
            return to_tool_result(ToolRefusal.definition_not_held(definition_id=spec_id))
        refusal = from_upstream_error(exc, tool="get_data")
        if admission is not None:
            refusal = declined_in_background(refusal, exc)
        return minted(to_tool_result(refusal))
    if isinstance(resolved, ToolResult):
        return minted(resolved)
    payload, operation_poll = resolved
    return await _finish_mint_response(
        payload,
        requested_spec_id=spec_id,
        options=options,
        scope=wire_scope,
        entity_labels=entity_labels,
        dropped_roles=dropped_roles,
        settings=settings,
        deadline=deadline,
        asked_for_kinds=place_types or without_party_totals,
        operation_poll=operation_poll,
        breakdown=(
            None
            if breakdown is None
            else BreakdownLevel(code_system=breakdown.code_system, level=breakdown.level)
        ),
    )


@dataclass(frozen=True, kw_only=True)
class RootMint:
    """A root frame `mint_recorded_root` confirmed in the materialisation store.

    `frame` is the pair the store holds it under, and `dataset` the pair apis names
    the materialisation by.
    """

    frame: FrameRef
    dataset: FrameRef


async def mint_recorded_root(
    record: MintRecord, *, deadline: CallDeadline
) -> RootMint | QueuedOperation | ToolResult:
    """Mint the dataset `record` names again, with the `options` and `scope` it
    records, sent as recorded, and register the current frame of that rendering in
    the store. The frame is then read with the rendering the recipe recorded, so a
    replay's recipe keeps the stored normal form, which names each root's options.
    apis accepts the options its mint request model declares, and refuses any other
    under its own code, such as `column_unknown` for a column it does not name.

    This is `get_data`'s mint without its model-facing parts. No entity name is
    resolved, since a recorded scope already holds dcids, and no digest, statistics
    or resource link is built. The request is `get_data`'s own: `record.dataset.spec_id`
    with `record.scope`, the stored definition beside it when the
    definition store holds one, and those `options`. It goes through
    `_post_mint`, so the current `CallBudget` sizes the POST and the mint ledger
    admits it, and `materialise_and_register` registers the frame and writes the
    mint record of its current pair.

    It does not wait on a queued mint. A 202 whose operation is unfinished returns
    the `QueuedOperation` at once (`operations.operation_without_waiting`). The
    caller sends the same mint again later, and apis answers with the same
    operation, or with the manifest once it is done, so a repeat submits nothing new.

    A re-mint under a new identity is not written to the definition store. The
    returned `dataset.spec_id` then differs from `record.dataset.spec_id`, and the
    caller decides what that means.

    Args:
        record: The mint record of the root to mint again.
        deadline: Bounds every step, as a `get_data` call's deadline does.

    Returns:
        A `RootMint` once the store holds the frame. A `QueuedOperation` for a mint
        apis queued and has not finished. A refusal `ToolResult` otherwise,
        which is `service_unavailable` with a wait when the mint succeeded and the
        frame could not be fetched or stored inside `deadline`.
    """
    config = settings()
    client = get_client()
    minted_response = await _mint_recorded_response(
        client, record, settings=config, deadline=deadline
    )
    if isinstance(minted_response, ToolResult):
        return minted_response
    payload, options = minted_response
    if isinstance(payload, QueuedOperation | ToolResult):
        return payload
    try:
        manifest = strip_manifest(payload)
    except ValidationError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail="the mint response did not match the manifest shape this service "
                f"expects: {render_validation_errors_without_input(exc, Manifest)}"
            )
        )

    outcome = await materialise_and_register(
        manifest=_narrowed_to_rendering(manifest, options=options),
        settings=config,
        writer=current_writer(),
        options=options,
        scope=record.scope,
        deadline=deadline,
    )
    if outcome.status == "refused":
        assert outcome.refusal is not None
        return to_tool_result(outcome.refusal)
    if outcome.status == "degraded":
        return to_tool_result(
            ToolRefusal.service_unavailable(
                service="the frame store",
                detail="the dataset was minted, and its frame could not be fetched and "
                f"stored inside this call's deadline ({outcome.degraded_reason})",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        )
    assert outcome.frame_ref is not None  # set on every outcome but a refusal
    return RootMint(
        frame=outcome.frame_ref,
        dataset=FrameRef(
            spec_id=manifest.definition.spec_id, content_version=manifest.content_version
        ),
    )


async def _mint_recorded_response(
    client: UpstreamClient,
    record: MintRecord,
    *,
    settings: Settings,
    deadline: CallDeadline,
) -> tuple[dict[str, Any] | QueuedOperation, Mapping[str, Any]] | ToolResult:
    """Mint `record` with its recorded options and resolve one already-terminal queued
    response without waiting. The mint carries the stored definition beside the
    `spec_id` when the definition store holds one. A frame layout's recorded `columns`
    are sent sorted and listed once (`canonical_columns`), the order dfo-apis reads a
    root's file under, so a record minted in another order pins the file its root reads."""
    spec_id = record.dataset.spec_id
    identity = await load_identity_or_refuse(spec_id, deadline=deadline)
    if isinstance(identity, ToolResult):
        return identity
    options = canonical_columns(record.options)
    mint_input: dict[str, Any] = {"kind": "spec_id", "spec_id": spec_id, "scope": record.scope}
    if identity is not None:
        mint_input["definition"] = {
            "schema_version": SCHEMA_VERSION,
            "spec_id": spec_id,
            "identity": identity,
        }
    request_body = {
        "schema_version": SCHEMA_VERSION,
        "input": mint_input,
        "options": options,
    }
    try:
        posted = await _post_mint(
            client, request_body, spec_id=spec_id, settings=settings, deadline=deadline
        )
        if isinstance(posted, ToolResult):
            return posted
        payload = await _manifest_payload_without_waiting(
            posted,
            client=client,
            settings=settings,
            deadline=deadline,
            raise_upstream_error=True,
        )
    except UpstreamError as exc:
        if identity is None and exc.code == "spec_not_found":
            return to_tool_result(ToolRefusal.definition_not_held(definition_id=spec_id))
        return to_tool_result(from_upstream_error(exc, tool="get_data"))
    if isinstance(payload, ToolResult):
        return payload
    return payload, options


async def _manifest_payload_without_waiting(
    response: httpx2.Response,
    *,
    client: UpstreamClient,
    settings: Settings,
    deadline: CallDeadline,
    raise_upstream_error: bool = False,
) -> dict[str, Any] | QueuedOperation | ToolResult:
    """The mint route's manifest payload, or the operation a 202 queued and has not
    finished. `_mint_payload_or_refusal` for a caller that does not wait."""
    payload = _mint_json_or_refusal(response)
    if isinstance(payload, ToolResult) or response.status_code != 202:
        return payload
    resolved = await operation_without_waiting(
        client=client,
        submit_payload=payload,
        deadline=deadline,
        poll_interval_s=settings.operation_poll_interval_s,
        raise_upstream_error=raise_upstream_error,
    )
    return resolved.manifest_payload if isinstance(resolved, ResolvedOperation) else resolved


def _places_named(refs: Sequence[str], entity_labels: Mapping[str, str]) -> str:
    """`refs` for a refusal message, each named by its label, the rest only counted.

    A model repeats this message to the user, so a place this call holds no label
    for, such as one the spec's identity binds, is counted and never shown as its dcid.
    """
    named = [entity_labels[ref] for ref in refs if ref in entity_labels]
    unnamed = len(refs) - len(named)
    if not unnamed:
        return render_dcids(named, {})
    noun = "place" if unnamed == 1 else "places"
    return f"{render_dcids(named, {})} and {unnamed} more {noun}" if named else f"{unnamed} {noun}"


# The background mints whose POST is still open, so none is collected mid-flight
# and `aclose_mints` can close them at shutdown.
_background_mints: set[asyncio.Task[ToolResult]] = set()


async def posted_in_background(
    mint: Callable[..., Coroutine[Any, Any, ToolResult]], *, spec_id: str
) -> ToolResult:
    """Run `mint` as a task of its own and answer once its POST is written out,
    with `background_result` outcome `"posted"`, or once it ends, with its result,
    whichever comes first. A mint that ends cancelled, as `aclose_mints` ends one,
    answers `"posted"` when its POST was written out, else refuses `mint_not_sent`,
    retryable, since apis received nothing.

    The task keeps the POST open until apis answers: apis runs the mint on CPU
    that Cloud Run allocates only while the request is open.
    """
    sent = asyncio.Event()
    task = asyncio.create_task(mint(on_sent=sent.set))
    _background_mints.add(task)
    task.add_done_callback(
        functools.partial(
            _background_mint_done,
            spec_id=spec_id,
            caller=current_writer(),
            started=time.monotonic(),
        )
    )
    sent_wait = asyncio.ensure_future(sent.wait())
    try:
        await asyncio.wait({task, sent_wait}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        sent_wait.cancel()
    # A cancellation of the caller's own task raises out of the wait above, so a
    # `task` that ended cancelled was cancelled by something else: `aclose_mints`.
    if not task.done() or (task.cancelled() and sent.is_set()):
        return background_result(spec_id=spec_id, outcome="posted")
    if task.cancelled():
        refusal = ToolRefusal.mint_not_sent(spec_id=spec_id, retry_after_s=DEADLINE_RETRY_AFTER_S)
        return to_tool_result(refusal)
    return task.result()


def _background_mint_done(
    task: asyncio.Task[ToolResult], *, spec_id: str, caller: str, started: float
) -> None:
    """Forget `task` and log how apis answered its POST (`declined` when apis had
    no room for it, else the outcome or refusal code), with the caller and the
    seconds since the call started, so the line joins the caller's own."""
    _background_mints.discard(task)
    if task.cancelled():
        outcome = "cancelled"
    elif (exc := task.exception()) is not None:
        outcome = f"error:{type(exc).__name__}"
    else:
        outcome = background_outcome(task.result().structured_content)
    logger.info(
        "background mint answered: spec_id=%s caller=%s outcome=%s elapsed_s=%.2f",
        spec_id,
        caller,
        outcome,
        time.monotonic() - started,
    )


async def aclose_mints() -> None:
    """Close every background mint and every mint POST still open, at shutdown,
    before the upstream client closes. A POST a foreground call joined outlives its
    background caller, so cancelling the callers alone leaves it running. Each closed
    POST's waiters refuse as for any POST closed under them
    (`_OpenPost.left_unanswered`), and a caller still waiting in
    `posted_in_background` answers as that function says. apis runs on any mint it
    admitted.

    No call sends a POST after the close until `reopen_mints` (`_post_mint`): a
    POST closed before its write frees its ledger slot and wakes the calls joined to
    it and queued for the slot, which would otherwise each post after the drain, and
    a call that starts after the drain would post as the client closes."""
    global _mint_drains, _mints_closed  # noqa: PLW0603 -- per process, read by `_post_mint`
    _mint_drains += 1
    _mints_closed = True
    tasks = [*_background_mints, *(post.task for post in _open_mint_posts.values())]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def reopen_mints() -> None:
    """Let `_post_mint` send POSTs again after `aclose_mints` closed them. data-mcp's
    lifespan calls it as it starts, so a later lifespan in the same process mints."""
    global _mints_closed  # noqa: PLW0603 -- per process, read by `_post_mint`
    _mints_closed = False
