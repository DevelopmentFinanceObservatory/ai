"""Fetches a `get_data` mint's artifact bytes, parses them into a `Frame`, and
registers the result in the shared materialisation store under its frame
reference (`frame_ref_for`) -- the step that closes the gap between a mint and
an analysis-mcp verb's own `frame_ref` resolution.

The frame held under an apis service pair `{spec_id, content_version}` is that
version's canonical frame, the one its `content_version` names. A mint with no
`options.columns`, no `options.groupby` and no `options.without_party_totals`
registers it under the mint's own pair:
the bytes are the version's `CANONICAL_FRAME_RENDERING` artifact, which the
snapshot route lists, and the frame is registered only when
`mint_content_version(frame_sha256=frame_sha256(frame))` is that
`content_version`. Every other mint registers the artifact of its own rendering
under a pair `frame_ref_for` derives from its columns, groupby, cut and the digest of
the artifact it is read from, unchecked against the token, since a selection, a sum or a
cut is a different frame. apis keeps the `content_version` when it renders a rendering's
cells another way and links a new artifact, so the digest makes that a new frame. A mint
with `options.without_party_totals` names apis' version of the frame without group
totals, so the pair it registers under holds the rows apis serves for it.

Each mint that reads or parses the frame also writes its mint record
(`common.materialisation.MintRecord`) to the store: the apis pair, the
`options` and `scope` the mint was sent with, which a later mint of the same
rendering needs and the frame's own trace does not hold, and the frame's
distinct StatVar count.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta, tzinfo
from functools import partial
from types import MappingProxyType
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx2
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from common.call_limit import CallDeadline
from common.logging import JSON_FIELDS
from common.materialisation import (
    DEFAULT_MINT_OPTIONS,
    KIND_COLUMNS,
    WITHOUT_PARTY_TOTALS,
    FrameExpired,
    FrameIntegrityError,
    FrameRef,
    FrameTooLarge,
    MaterialisationStore,
    MaterialisationTrace,
    MintRecord,
    frame_from_verified_parquet_bytes,
    frame_ref_for,
    get_store,
    normal_groupby,
    requests_kinds,
)
from common.move_facts import CALENDAR_YEAR
from common.place_type import pooling_refused_by_columns, role_columns
from common.row_budget import RowBudgetExhausted, RowClaim, row_budget
from dfo_analysis_engine.place_type import (
    PARTY_KINDS,
    PARTY_ROLES,
    PLACE_LEVELS,
    TYPED_ROLES,
    UNTYPED,
    WHOLE_CELL,
    enrichment_role,
    kind_column,
    levels_of,
    type_column,
    whole_column,
)
from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    Frame,
    FrameError,
    UnitRequest,
    array_kernel,
    build_frame_from_arrow,
    call_kernel,
    canonical_frame_schema,
    frame_sha256,
    map_units,
    mint_content_version,
    unit_cell_array,
    unit_cell_from_json,
    unit_codes,
)
from dfo_frame_grammar.grammar import validate_unit_request
from dfo_spec_kit.registry import FLOW_ROLE_AXES
from fastmcp.exceptions import ResourceError
from pydantic import ValidationError

from data_mcp.client_holder import get_client
from data_mcp.deadline import DEADLINE_RETRY_AFTER_S
from data_mcp.manifest import ArtifactEntry, Manifest
from data_mcp.settings import Settings
from data_mcp.tool_errors import ToolRefusal

__all__ = [
    "CANONICAL_FRAME_RENDERING",
    "DEFAULT_MINT_OPTIONS",
    "KIND_COLUMNS",
    "WITHOUT_PARTY_TOTALS",
    "DegradedReason",
    "MaterialisationOutcome",
    "TableFacts",
    "frame_from_parquet_bytes",
    "frame_ref_for",
    "materialise_and_register",
    "recorded_stamp",
]

logger = logging.getLogger(__name__)

# The warning `_table_facts_or_none` logs when a frame's `TableFacts` cannot be read.
NEXT_LINE_FACTS_FAILED = "next_line_facts_failed"
# The warning `_read_table_facts` logs when the read outlasts `TABLE_FACTS_BUDGET_S`.
NEXT_LINE_FACTS_SLOW = "next_line_facts_slow"
# The warning `_read_table_facts` logs when the deadline leaves no time to start the read.
NEXT_LINE_FACTS_SKIPPED = "next_line_facts_skipped"
# How long a frame's `TableFacts` may take to read. They take about 17 ms on a
# 250,000-row frame, so this leaves room for a loaded instance and bounds what the line
# adds to a call.
TABLE_FACTS_BUDGET_S = 0.5

# The mint option that asks apis to add the enrichment the version's own role columns take
# (apis' `MintOptions.enrichment`). apis answers as a mint naming the columns it resolved to,
# and the manifest's artifact lists them in its `rendering`, so a frame minted with it is
# named by them (`resolved_options`).
ENRICHMENT = "enrichment"
DEFAULT_ENRICHMENT = "default"

# The bare link GET has its own small retry budget (see `_fetch_artifact_bytes_uncapped`'s
# docstring): this hop is idempotent, so a handful of quick retries costs little and buys
# resilience against a transient GCS blip. `artifact_link` (the link lookup) is never
# wrapped in a second retry loop of its own -- it already retries internally against
# apis' snapshot route.
_ARTIFACT_GET_ATTEMPTS = 3
_ARTIFACT_GET_BACKOFF_S = 0.5  # short: this hop is idempotent and cheap
_ARTIFACT_GET_TIMEOUT_S = 30.0

# The status the download link answers once its artifact has aged out of the working tier
# and cannot render again (`artifact_expired`), or its version was taken down
# (`snapshot_revoked`). Neither changes on a retry.
_ARTIFACT_GONE_STATUS = 410

# Seconds of a caller's deadline the fetch leaves unspent, for the digest check,
# parse and store write in `_verify_parse_and_register` after it.
_STORE_WRITE_RESERVE_S = 10.0

# The least fetch budget worth starting a fetch with. The store read must end with
# this plus `_STORE_WRITE_RESERVE_S` still left, so the fetch after a read that runs
# out still gets at least this much.
_MIN_FETCH_BUDGET_S = 5.0

# Seconds of a caller's deadline the store write leaves unspent, for the caller's
# rendering of its result.
_AFTER_WRITE_RESERVE_S = 3.0

# Seconds before the mint record write's own bound that a fetched frame's facts read must
# end by, so the record write keeps them whatever the read takes. The record is one small
# object, written in one store request.
_MINT_RECORD_WRITE_RESERVE_S = 1.0

# The `rendering` apis links every version's canonical frame under
# (`datasets_api.render.CANONICAL_FRAME_RENDERING`). The snapshot route lists it,
# and a mint's own response does not.
CANONICAL_FRAME_RENDERING: Mapping[str, object] = MappingProxyType({"format": "frame"})

# Every role column apis reads as a party of a flow and gives a `{role}_party_kind` column when
# asked for the kinds: each graph role with a flow axis and each axis label. The roles come from
# dfo-spec-kit's `FLOW_ROLE_AXES`, so a role the kit adds is covered here with no edit. The tables
# data-mcp serves today spell their sides `PARTY_ROLES`, a subset of these.
FLOW_PARTY_ROLE_COLUMNS: frozenset[str] = frozenset(FLOW_ROLE_AXES) | frozenset(
    FLOW_ROLE_AXES.values()
)

# apis marks the rendering of a file it rendered after a failed graph metadata read with
# `metadata: "incomplete"` (apis' `render.incomplete_rendering`). No request sends it.
METADATA_KEY = "metadata"
METADATA_INCOMPLETE = "incomplete"


def resolved_options(options: Mapping[str, Any], *, manifest: Manifest) -> Mapping[str, Any]:
    """`options` as the rendering apis minted for them. An `enrichment: "default"` request
    is the `rendering` of the one data artifact the mint's manifest lists for it, which
    names the columns apis resolved the enrichment to. That artifact's rendering, its
    columns aside, is the request's, and its columns hold every requested one. A mint
    response lists only the rendering it served and the series statistics. An
    incomplete artifact (`is_incomplete_rendering`) resolves to its `complete_rendering`,
    the rendering a later request for a complete file sends. Any other `options`, and a
    manifest listing no such rendering or more than one, are returned as sent, so the
    frame read refuses for want of its rendering.
    """
    if options.get(ENRICHMENT) != DEFAULT_ENRICHMENT:
        return options
    base = {key: value for key, value in options.items() if key not in (ENRICHMENT, "columns")}
    requested = set(options.get("columns") or ())
    served: list[dict[str, Any]] = []
    for artifact in manifest.artifacts:
        rendering = complete_rendering(artifact.rendering)
        if (
            {key: value for key, value in rendering.items() if key != "columns"} == base
            and isinstance(columns := rendering.get("columns", []), list)
            and requested <= set(columns)
            and rendering not in served
        ):
            served.append(rendering)
    if len(served) != 1:
        return options
    return dict(served[0])


# Every reserved column name `build_frame_from_arrow` recognises -- everything else in a
# fetched artifact's own schema is a role key. Imported from `dfo_frame_grammar.grammar`'s
# own constants rather than hardcoded here, so this set can never drift from what
# `build_frame_from_arrow` enforces.
_RESERVED_COLUMNS = frozenset(
    {STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN, UNIT_COLUMN, STATUS_COLUMN}
    | set(FACET_IDENTITY_COLUMNS)
)


# Why a `"degraded"` outcome holds no confirmed frame. `"fetch"`: the store answered
# with a miss and the artifact bytes were not fetched. `"store_unchecked"`: the store
# read ran out of deadline, so the frame may be held, and the bytes were not fetched.
# `"store_write"`: the bytes were fetched and parsed but the store write did not
# finish before the deadline.
DegradedReason = Literal["fetch", "store_unchecked", "store_write"]


@dataclass(frozen=True, kw_only=True)
class MaterialisationOutcome:
    """The result of one `materialise_and_register` call.

    `attempts` counts the bare link GET attempts actually made: `0` on the
    already-held no-op path, `1` on an ordinary successful fetch or a refusal reached
    before any GET. A `"degraded"` outcome's own count is however many GET attempts
    actually landed before the fetch gave up -- anywhere from `0` (a link lookup failure or a
    timeout before the first GET completed) up to `_ARTIFACT_GET_ATTEMPTS` (every attempt
    exhausted), never assumed to be the ceiling. `refusal` is set only when
    `status == "refused"`, and `degraded_reason` only when `status == "degraded"`. A
    `"store_write"` degrade's worker thread may still land the write. `role_keys` and
    `stat_var_count` are the frame's own role columns and distinct StatVars
    (`observed_shape`), and `family_summed` whether its `stat_var` column holds the
    family ref `dcid:<spec_id>` (`holds_family_ref`), all three set whenever this call
    read the held frame or parsed the fetched one: on every `"registered"` outcome and
    on a `"store_write"` degrade. `frame_ref` is the reference the frame is held under
    (`frame_ref_for`), set on every outcome but a refusal. `table_facts` is what
    `data_mcp.frame_facts` reads from the frame's cells (`table_facts`), set where
    `role_keys` is. The outcome holds no reference to the frame itself, so the frame's
    rows are freed when the row claim they were read under ends.
    """

    status: Literal["registered", "degraded", "refused"]
    attempts: int
    refusal: ToolRefusal | None = None
    degraded_reason: DegradedReason | None = None
    role_keys: tuple[str, ...] | None = None
    stat_var_count: int | None = None
    family_summed: bool | None = None
    frame_ref: FrameRef | None = None
    table_facts: TableFacts | None = dataclass_field(default=None, compare=False)


@dataclass(frozen=True, kw_only=True)
class TableFacts:
    """What `data_mcp.frame_facts` reads from a frame's cells, taken while its rows are
    claimed (`common.row_budget`). On a 250,000-row frame of three role columns and 66
    years, `table_facts` takes about 17 ms (median of 5), of which `growth_ends` takes
    8.5 ms.

    Attributes:
        pooling_refused: `pooling_refused_by_role`'s verdict for each typed role.
        calendar_years: Whether every `time_period` cell is a calendar year, such as
            `2024`.
        period_count: How many distinct `time_period` cells the rows hold, whatever
            their grain, or `None` when the column is missing or holds a null.
        growth_ends: The first `time_period` cell, the least as text, with every cell in
            which some entity of the first, one value of every role column, also holds
            rows, or `None` when a `time_period` cell is null or missing.
        facets_uniform: Whether the rows hold at most one provenance and one
            measurementMethod, as the engine's `facet_heterogeneous` check reads the
            frame, or `None` when a facet column is missing.
    """

    pooling_refused: Mapping[str, bool]
    calendar_years: bool
    facets_uniform: bool | None
    period_count: int | None
    growth_ends: tuple[str, frozenset[str]] | None


# The facts of a frame whose cells were not read in time: no typed role's verdict, no
# calendar years and no facet verdict, so the line leaves out every move they guard.
UNREAD_TABLE_FACTS = TableFacts(
    pooling_refused={},
    calendar_years=False,
    facets_uniform=None,
    period_count=None,
    growth_ends=None,
)


async def materialise_and_register(
    *,
    manifest: Manifest,
    settings: Settings,
    writer: str,
    options: Mapping[str, Any],
    scope: Mapping[str, Any] | None = None,
    transport: httpx2.AsyncBaseTransport | None = None,
    deadline: CallDeadline | None = None,
    kinds_asked: bool = False,
    read_table_facts: bool = False,
) -> MaterialisationOutcome:
    """Fetch, parse, and register the frame `manifest` names, or report why it couldn't.

    `options` is the mint request's `options`. The frame registers under the
    reference `frame_ref_for` gives the manifest's pair, `options.columns`,
    `options.groupby` and `options.without_party_totals`. With none of them, that is
    the manifest's own pair, and the bytes
    are the version's canonical frame, found on the snapshot route
    (`_locate_canonical_frame`) and checked against the pair's `content_version`
    before the write (`_parse_and_register`). Otherwise the bytes are the artifact
    of the manifest whose `rendering`, or whose incomplete twin's complete rendering,
    equals `options` (`select_requested_artifact`),
    and its `artifact_digest` names the reference too, so a frame held from a file apis
    has since replaced is not the one this mint reads. A manifest that lists no such
    artifact refuses before the store is read.

    `scope` is the mint request's `scope`, `None` for a mint that sent none. The mint
    record keeps `options` as sent, `groupby.by` in the order given, since apis renders
    the artifact the record's digest names under those options. Every
    outcome that read or parsed the frame also writes its mint record
    (`_write_mint_record`), whether this call registered the frame or found it held,
    so a frame stored without a record gains one the next time it is minted. A refusal writes none, and neither does a degraded outcome that saw no
    frame: the record states the frame's StatVar count, the store keeps the first
    record written under a pair, and one written without the count would stand for
    good. The one record written without a frame in view is a bare read's
    (`common.materialisation.record_bare_read`), which holds no `groupby`.

    Called once per successful `get_data` mint, after the manifest itself has already
    validated. Checks the store first: a pair already held, read back under a row claim
    and passing every check that read makes, is a no-op with no fetch, since `get_data`
    may be called again for exactly this reason (see the degraded-fetch note
    `get_data_digest.py` renders). A held pair that fails the store's own integrity or
    size check on that read is refused rather than treated as a miss: the store is
    content-addressed and insert-only, so a held-but-broken object can't be healed by
    falling through to re-register (see `frame_integrity_failed`'s and `over_ceiling`'s
    own factories for what each case tells the caller). Otherwise fetches the
    requested artifact, bounds its row count from Parquet metadata alone
    (before any row is parsed), parses it into a `Frame`, and registers it under
    its frame reference.

    A call that asks for the party kinds, by `kinds_asked` or a kind token in
    `options.columns`, needs `{role}_party_kind` beside every flow party role column
    the frame holds (`FLOW_PARTY_ROLE_COLUMNS`, `_kind_columns_refusal`), or it refuses
    `upstream_response_unusable`. A fetched artifact is checked on its footer's columns,
    after the row ceiling and before any row is claimed, stored or recorded. A held pair is
    checked on the columns read back, whoever wrote it. This check covers `get_data` and
    `mint_recorded_root`'s replays alike. A frame with no flow party role column passes.

    Returns a `"degraded"` outcome when the artifact bytes could not be fetched within
    budget: the mint itself succeeded and named a real, durable result, and throwing that
    away would waste a call that can already run up to 125 seconds. A call that asks for
    the kinds refuses `service_unavailable` with a wait instead whenever the frame's
    columns were never read, a `"fetch"` or `"store_unchecked"` degrade, since the frame
    its reference names could not be checked. A genuinely unusable manifest or artifact
    refuses -- see each refusal branch below for which.

    `read_table_facts` asks a registered outcome to carry the frame's `TableFacts`,
    read under the same row claim as the frame, for a caller that renders a `Next:`
    line (`get_data`).

    `deadline` bounds each step. The store read must end with `_MIN_FETCH_BUDGET_S`
    plus `_STORE_WRITE_RESERVE_S` left, and one that runs out is followed by a fetch
    whose failure degrades with `degraded_reason="store_unchecked"`. The
    fetch's wall-clock budget is `settings.artifact_fetch_budget_s`, cut to what
    `deadline` leaves once `_STORE_WRITE_RESERVE_S` is held back for the store write;
    under `_MIN_FETCH_BUDGET_S` the fetch is not started and the outcome is degraded.
    The store write must end with `_AFTER_WRITE_RESERVE_S` left, and one that runs out
    degrades with `degraded_reason="store_write"`. The mint record write must end by
    the same instant, and a fetched frame's facts read ends
    `_MINT_RECORD_WRITE_RESERVE_S` before it.
    """
    stamp = _named_stamp(manifest, options=options)
    ref = _ref_or_refusal(manifest, options=options, stamp=stamp)
    if isinstance(ref, MaterialisationOutcome):
        return ref
    kinds_asked = kinds_asked or requests_kinds(options.get("columns") or ())
    outcome = await _register(
        ref,
        manifest=manifest,
        options=options,
        stamp=stamp,
        settings=settings,
        writer=writer,
        transport=transport,
        deadline=deadline,
        kinds_asked=kinds_asked,
        read_table_facts=read_table_facts,
    )
    if outcome.status == "refused":
        return outcome
    if kinds_asked and outcome.status == "degraded" and outcome.role_keys is None:
        return MaterialisationOutcome(
            status="refused",
            attempts=outcome.attempts,
            refusal=ToolRefusal.service_unavailable(
                service="the frame store",
                detail=f"the frame of {ref.spec_id} could not be read inside this call's "
                f"deadline ({outcome.degraded_reason}), so its party kind columns could not "
                "be checked",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            ),
        )
    if outcome.stat_var_count is not None:
        await _write_mint_record(
            MintRecord(
                frame=ref,
                # The pair `_ref_or_refusal` has already checked against `FrameRef`'s shape.
                dataset=FrameRef(
                    spec_id=manifest.definition.spec_id, content_version=manifest.content_version
                ),
                options=dict(options),
                scope=dict(scope or {}),
                stat_var_count=outcome.stat_var_count,
                enrichment_stamp=stamp,
                artifact_digest=_named_digest(manifest, options=options, ref=ref),
            ),
            deadline=deadline,
        )
    return replace(outcome, frame_ref=ref)


async def _write_mint_record(record: MintRecord, *, deadline: CallDeadline | None) -> None:
    """Write `record` to the store while `_AFTER_WRITE_RESERVE_S` of `deadline` remains.

    The store keeps the first record written under a pair, so this is safe on every
    mint. A write that runs out of deadline is logged and left, since the frame is
    registered either way, and the next mint of the pair writes the record again.
    """
    write_deadline = deadline.reserving(_AFTER_WRITE_RESERVE_S) if deadline is not None else None
    try:
        async with asyncio.timeout(_seconds_left(write_deadline)):
            await get_store().put_mint_record(record)
    except TimeoutError:
        logger.warning(
            "materialise_and_register: the mint record write for %s/%s ran out of deadline",
            record.frame.spec_id,
            record.frame.content_version,
        )


async def _register(
    ref: FrameRef,
    *,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    settings: Settings,
    writer: str,
    transport: httpx2.AsyncBaseTransport | None,
    deadline: CallDeadline | None,
    kinds_asked: bool,
    read_table_facts: bool,
) -> MaterialisationOutcome:
    """`materialise_and_register` for the frame held under `ref`, named under `stamp`
    (`_named_stamp`) and the requested artifact's digest (`_requested_digest`)."""
    # `frame_ref_for` keeps the mint's own pair exactly for the version's canonical
    # frame, and names every other rendering by its options and its artifact's digest. A
    # manifest without the requested rendering names no frame a held one could be, so it
    # refuses before the store is read, whatever deadline is left.
    canonical = ref == FrameRef(
        spec_id=manifest.definition.spec_id, content_version=manifest.content_version
    )
    requested = None if canonical else select_requested_artifact(manifest, options=options)
    if not canonical and requested is None:
        return _no_artifact_refusal(listed_by="the mint's manifest", rendering=options)

    store = get_store()
    checked = await _check_store(
        store,
        ref,
        max_frame_rows=settings.max_frame_rows,
        deadline=deadline,
        read_table_facts=read_table_facts,
    )
    if isinstance(checked, MaterialisationOutcome):
        return _held_kinds_checked(checked, spec_id=ref.spec_id, kinds_asked=kinds_asked)
    fetch_failure_reason = checked

    budget_s = settings.artifact_fetch_budget_s
    if deadline is not None:
        budget_s = min(budget_s, deadline.remaining() - _STORE_WRITE_RESERVE_S)
        if budget_s < _MIN_FETCH_BUDGET_S:
            logger.warning(
                "materialise_and_register: only %.1fs of deadline left to fetch %s/%s; "
                "not starting the fetch",
                budget_s,
                ref.spec_id,
                ref.content_version,
            )
            return MaterialisationOutcome(
                status="degraded", attempts=0, degraded_reason=fetch_failure_reason
            )

    if canonical:
        started = asyncio.get_running_loop().time()
        located = await _locate_canonical_frame(
            ref, budget_s=budget_s, fetch_failure_reason=fetch_failure_reason
        )
        if isinstance(located, MaterialisationOutcome):
            return located
        artifact_digest, link = located
        budget_s -= asyncio.get_running_loop().time() - started
    else:
        assert requested is not None  # refused above
        artifact_digest, link = requested.artifact_digest, None
    progress = _FetchProgress()
    fetched = await _fetch_artifact_bytes(
        subject_id=ref.spec_id,
        # The artifact sits under apis' own pair, whatever the rendering.
        content_version=manifest.content_version,
        artifact_digest=artifact_digest,
        link=link,
        transport=transport,
        budget_s=budget_s,
        progress=progress,
    )
    if fetched is None:
        return MaterialisationOutcome(
            status="degraded", attempts=progress.attempts, degraded_reason=fetch_failure_reason
        )

    return await _verify_parse_and_register(
        fetched=fetched,
        artifact_digest=artifact_digest,
        canonical=canonical,
        ref=ref,
        manifest=manifest,
        options=options,
        stamp=stamp,
        settings=settings,
        writer=writer,
        store=store,
        kinds_asked=kinds_asked,
        read_table_facts=read_table_facts,
        write_deadline=deadline.reserving(_AFTER_WRITE_RESERVE_S) if deadline is not None else None,
    )


def _held_kinds_checked(
    checked: MaterialisationOutcome, *, spec_id: str, kinds_asked: bool
) -> MaterialisationOutcome:
    """`checked`, the outcome the store read settled on, or the refusal of a held frame of
    `spec_id` that lacks a flow party role's kind column when the call asked for the kinds
    (`_kind_columns_refusal`), read off the columns the frame was read back with."""
    if not kinds_asked or checked.role_keys is None:
        return checked
    refusal = _kind_columns_refusal(
        checked.role_keys, frame=f"the frame this service holds for {spec_id}"
    )
    if refusal is None:
        return checked
    return MaterialisationOutcome(status="refused", attempts=0, refusal=refusal)


def _no_artifact_refusal(*, listed_by: str, rendering: Mapping[str, Any]) -> MaterialisationOutcome:
    """The refusal for a document that lists no artifact under `rendering`."""
    return MaterialisationOutcome(
        status="refused",
        attempts=0,
        refusal=ToolRefusal.upstream_response_unusable(
            detail=f"{listed_by} lists no artifact with the rendering "
            f"{json.dumps(dict(rendering), sort_keys=True)}"
        ),
    )


async def _locate_canonical_frame(
    ref: FrameRef, *, budget_s: float, fetch_failure_reason: DegradedReason
) -> tuple[str, str] | MaterialisationOutcome:
    """The digest and stable link of the canonical frame of the version `ref` names,
    read off the snapshot route within `budget_s`, or the outcome when there is none.

    A snapshot that lists no `CANONICAL_FRAME_RENDERING` artifact refuses as a
    manifest without the requested rendering does. A snapshot read that fails or runs
    out of `budget_s` degrades with `fetch_failure_reason`, as a failed fetch does.

    `artifact_link_by_rendering` is imported here for the reason
    `_fetch_artifact_bytes_uncapped` gives.
    """
    from data_mcp.artifact_resource import artifact_link_by_rendering  # noqa: PLC0415

    try:
        async with asyncio.timeout(budget_s):
            located = await artifact_link_by_rendering(
                ref.spec_id, ref.content_version, CANONICAL_FRAME_RENDERING
            )
    except (ResourceError, TimeoutError) as exc:
        logger.warning(
            "materialise_and_register: could not read the snapshot of %s/%s: %s",
            ref.spec_id,
            ref.content_version,
            exc or "out of budget",
        )
        return MaterialisationOutcome(
            status="degraded", attempts=0, degraded_reason=fetch_failure_reason
        )
    if located is None:
        return _no_artifact_refusal(
            listed_by="the version's snapshot", rendering=CANONICAL_FRAME_RENDERING
        )
    return located


async def _check_store(
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    max_frame_rows: int,
    read_table_facts: bool,
    deadline: CallDeadline | None,
) -> MaterialisationOutcome | DegradedReason:
    """The outcome the store read settles on its own, or the reason a failed fetch
    after it reports.

    A held pair that passes every check the store's read makes is a no-op carrying
    the held frame's role keys and StatVar count, and a held pair that fails the
    store's integrity or size check refuses. A miss or an expired pair returns
    `"fetch"`, and a read that runs out of deadline returns `"store_unchecked"`,
    since the pair may be held. A held pair's rows are claimed
    before it is read (`_read_held`), a claim that does not fit refuses
    `service_unavailable`, and a pair over `max_frame_rows` refuses `over_ceiling`.

    `read_table_facts` reads a hit's `TableFacts` after the store read's deadline, under
    the same row claim and their own bound (`_read_table_facts`), so a slow facts read
    leaves a hit a hit.
    """
    with ExitStack() as claims:
        held = await _checked_read(
            store, ref, max_frame_rows=max_frame_rows, deadline=deadline, claims=claims
        )
        if not isinstance(held, _Held):
            return held
        if not read_table_facts:
            return held.outcome
        facts = await _read_table_facts(held.frame, ref=ref, claim=held.claim)
        return replace(held.outcome, table_facts=facts)


@dataclass(frozen=True, kw_only=True)
class _Held:
    """A cache hit's outcome, with the frame read back and the claim on its rows."""

    outcome: MaterialisationOutcome
    frame: Frame
    claim: RowClaim


async def _checked_read(
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    max_frame_rows: int,
    deadline: CallDeadline | None,
    claims: ExitStack,
) -> _Held | MaterialisationOutcome | DegradedReason:
    """`_check_store`'s store read, bounded by the deadline it leaves the fetch, with
    a hit's row claim entered on `claims`."""
    read_deadline = (
        deadline.reserving(_STORE_WRITE_RESERVE_S + _MIN_FETCH_BUDGET_S)
        if deadline is not None
        else None
    )
    try:
        async with asyncio.timeout(_seconds_left(read_deadline)):
            held = await _read_held(store, ref, max_frame_rows=max_frame_rows, claims=claims)
    except TimeoutError:
        logger.warning(
            "materialise_and_register: the store read for %s/%s ran out of deadline; "
            "fetching without knowing whether it holds the pair",
            ref.spec_id,
            ref.content_version,
        )
        return "store_unchecked"
    except FrameExpired:
        return "fetch"  # re-register fresh; `put` heals the expiry
    except RowBudgetExhausted as exc:
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.row_budget_full(
                requested=exc.requested, free=exc.free, max_rows=exc.max_rows
            ),
        )
    except FrameIntegrityError as exc:
        # Content-addressed and insert-only, so falling through to re-register would
        # just hit the identical corrupted object again -- see
        # `materialise_and_register`'s own docstring.
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.frame_integrity_failed(
                spec_id=ref.spec_id, content_version=ref.content_version, reason=exc.reason
            ),
        )
    except FrameTooLarge as exc:
        # Falls through for the same reason as `FrameIntegrityError` above, though
        # the held object is exactly what was written -- just over the store's own
        # serve-back ceiling or this service's row ceiling, so only a narrower scope
        # gets past it.
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.over_ceiling(detail=exc.reason, ceiling_kind="bytes"),
        )
    return "fetch" if held is None else held


async def _read_held(
    store: MaterialisationStore, ref: FrameRef, *, max_frame_rows: int, claims: ExitStack
) -> _Held | None:
    """The no-op outcome of the frame the store holds under `ref` (`_read_outcome`), or
    `None` when the store does not hold `ref`. The frame is read in full under a claim on
    its rows, entered on `claims`, so a cache hit passes every check a read makes, the
    store's content-version check included, and is discarded when `claims` closes.

    The claim is the row count the store recorded, or `max_frame_rows` for an object
    stored without one, and the read refuses an object holding more rows than that
    before decoding it. Raises `FrameTooLarge` for a recorded count over
    `max_frame_rows`, `RowBudgetExhausted` when the rows do not fit, and whatever the
    store's `open` or `HeldFrame.read` raises. The claim stays held until the read's
    worker thread ends, even when the deadline cuts it off."""
    held = await store.open(ref)
    if held is None:
        return None
    if held.num_rows is not None and held.num_rows > max_frame_rows:
        raise FrameTooLarge(
            ref,
            reason=(
                f"stored frame has {held.num_rows} rows, over this service's "
                f"{max_frame_rows}-row ceiling"
            ),
        )
    rows = max_frame_rows if held.num_rows is None else held.num_rows
    claim = claims.enter_context(row_budget().claim(rows))
    frame, _trace = await claim.hold_through(held.read(max_rows=rows))
    return _Held(outcome=_read_outcome(frame, ref=ref, attempts=0), frame=frame, claim=claim)


def _seconds_left(deadline: CallDeadline | None) -> float | None:
    """What `asyncio.timeout` takes for `deadline`: `None` for no bound, never negative."""
    return max(deadline.remaining(), 0.0) if deadline is not None else None


async def _verify_parse_and_register(
    *,
    fetched: bytes,
    artifact_digest: str,
    canonical: bool,
    ref: FrameRef,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    settings: Settings,
    writer: str,
    store: MaterialisationStore,
    kinds_asked: bool,
    write_deadline: CallDeadline | None,
    read_table_facts: bool,
) -> MaterialisationOutcome:
    """Verify `fetched` against `artifact_digest`, bound and parse it into a
    `Frame`, and register the result under `ref` before `write_deadline` -- or the
    outcome for whichever step failed. Split out of `materialise_and_register` to keep
    that function's own return-statement count within this repo's lint bound.

    The artifact's rows are claimed from the process's frame row budget
    (`common.row_budget`) once its footer gives their count, and held through the parse
    and until the store write ends; a claim that does not fit refuses
    `service_unavailable`. Before the claim, a call that asks for the party kinds
    (`kinds_asked`) refuses when the footer's columns hold a flow party role without that
    role's kind column (`_kind_columns_refusal`), so no such frame is stored or recorded.
    """
    computed_digest = f"sha256:{hashlib.sha256(fetched).hexdigest()}"
    if computed_digest != artifact_digest:
        logger.warning(
            "materialise_and_register: fetched bytes for %s/%s do not hash to the "
            "advertised artifact_digest (advertised %s, computed %s)",
            ref.spec_id,
            ref.content_version,
            artifact_digest,
            computed_digest,
        )
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.upstream_response_unusable(
                detail="the fetched artifact bytes do not hash to the manifest's "
                f"advertised artifact_digest {artifact_digest!r}; "
                f"computed {computed_digest!r}"
            ),
        )

    try:
        row_count, columns = _parquet_footer(fetched)
    except pa.ArrowException as exc:
        return _unparseable(exc)
    if row_count > settings.max_frame_rows:
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.over_ceiling(
                detail=f"the fetched artifact parsed to {row_count} rows, over this "
                f"service's {settings.max_frame_rows}-row ceiling"
            ),
        )
    if kinds_asked and (
        refusal := _kind_columns_refusal(columns, frame=f"the frame apis served for {ref.spec_id}")
    ):
        return MaterialisationOutcome(status="refused", attempts=1, refusal=refusal)
    try:
        claim = row_budget().claim(row_count)
    except RowBudgetExhausted as exc:
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.row_budget_full(
                requested=exc.requested, free=exc.free, max_rows=exc.max_rows
            ),
        )
    with claim:
        return await _parse_and_register(
            fetched=fetched,
            canonical=canonical,
            ref=ref,
            manifest=manifest,
            options=options,
            stamp=stamp,
            writer=writer,
            store=store,
            claim=claim,
            write_deadline=write_deadline,
            read_table_facts=read_table_facts,
        )


def _unparseable(exc: Exception) -> MaterialisationOutcome:
    """The refusal for fetched bytes that do not parse into a valid frame."""
    return MaterialisationOutcome(
        status="refused",
        attempts=1,
        refusal=ToolRefusal.upstream_response_unusable(
            detail=f"the fetched artifact did not parse into a valid frame: {exc}"
        ),
    )


async def _parse_and_register(
    *,
    fetched: bytes,
    canonical: bool,
    ref: FrameRef,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    writer: str,
    store: MaterialisationStore,
    claim: RowClaim,
    write_deadline: CallDeadline | None,
    read_table_facts: bool,
) -> MaterialisationOutcome:
    """Parse `fetched` into a `Frame` and register it under `ref` before
    `write_deadline`, or the outcome for whichever step failed. `claim` holds the
    frame's rows until the store write ends, even when it outlives
    `write_deadline`.

    A `canonical` artifact is the version's canonical frame: it is read in the
    canonical layout (`frame_from_verified_parquet_bytes`, which refuses any other
    schema and trusts the cells), and registered only when its `frame_sha256` mints
    `ref.content_version`, so the frame held under an apis service pair is the one its
    token names. A mismatch refuses `upstream_response_unusable`. Any other artifact
    is a rendering, validated cell by cell (`frame_from_parquet_bytes`) and
    registered under its derived pair unchecked.

    The frame's trace keeps the mint's `options`, `stamp`, the stamp `ref` is named
    under, and the digest `ref` is named by (`_named_digest`).
    """
    # `pyarrow.ArrowException` (a 2xx response whose body isn't a valid/complete Parquet
    # file) and `KeyError` (a Parquet file missing its `time_period` or `value` column,
    # raised while decoding it) are neither one a `FrameError`, but a genuinely unusable
    # artifact either way -- all three are refused as a `FrameError` is. The trusting
    # decoder checks no row order, so a canonical frame's rows out of order or twice
    # over refuse here too, when its hash streams them (`row_key_not_increasing`).
    try:
        frame = (
            frame_from_verified_parquet_bytes(fetched)
            if canonical
            else frame_from_parquet_bytes(fetched)
        )
        minted = mint_content_version(frame_sha256=frame_sha256(frame)) if canonical else None
    except (FrameError, pa.ArrowException, KeyError) as exc:
        return _unparseable(exc)
    if canonical and minted != ref.content_version:
        logger.warning(
            "materialise_and_register: the canonical frame of %s/%s re-mints %s",
            ref.spec_id,
            ref.content_version,
            minted,
        )
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.upstream_response_unusable(
                detail=f"the canonical frame of {ref.spec_id} hashes to {minted!r}, "
                f"not to its content_version {ref.content_version!r}"
            ),
        )

    trace = MaterialisationTrace(
        upstream_trace=manifest.trace,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options=dict(options),
        enrichment_stamp=stamp,
        artifact_digest=_named_digest(manifest, options=options, ref=ref),
    )
    try:
        async with asyncio.timeout(_seconds_left(write_deadline)):
            await claim.hold_through(store.put(ref, frame=frame, trace=trace, writer=writer))
    except TimeoutError:
        # The store is insert-only and content-addressed, so a write the worker
        # thread lands later is the same object a retry would write. The row claim
        # stays held until that thread's write ends.
        logger.warning(
            "materialise_and_register: the store write for %s/%s ran out of deadline unconfirmed",
            ref.spec_id,
            ref.content_version,
        )
        return _read_outcome(frame, ref=ref, attempts=1, degraded_reason="store_write")
    except FrameTooLarge as exc:
        # `_verify_parse_and_register`'s row_count check bounds against this
        # service's own `settings.max_frame_rows`; the store's own `_max_frame_rows`
        # is a second, independently-owned constant (see `gcs_store.py`'s own
        # module docstring for why the two are never coupled), so a frame
        # that passed that check can still be refused here if that
        # constant is ever set lower. No object landed, so there is nothing
        # to register -- a refusal, not a raise.
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.over_ceiling(detail=exc.reason, ceiling_kind="rows"),
        )
    facts = (
        await _read_table_facts(
            frame,
            ref=ref,
            claim=claim,
            deadline=write_deadline.reserving(_MINT_RECORD_WRITE_RESERVE_S)
            if write_deadline is not None
            else None,
        )
        if read_table_facts
        else None
    )
    return _read_outcome(frame, ref=ref, attempts=1, table_facts=facts)


def _read_outcome(
    frame: Frame,
    *,
    ref: FrameRef,
    attempts: int,
    degraded_reason: DegradedReason | None = None,
    table_facts: TableFacts | None = None,
) -> MaterialisationOutcome:
    """The outcome of a call that read or parsed `frame`, registered unless
    `degraded_reason` says otherwise, carrying what the frame itself shows and
    `table_facts`, which a degraded outcome never carries. Every caller holds the
    claim on `frame`'s rows while this runs."""
    role_keys, stat_var_count = observed_shape(frame)
    facts = table_facts if degraded_reason is None else None
    return MaterialisationOutcome(
        status="registered" if degraded_reason is None else "degraded",
        attempts=attempts,
        degraded_reason=degraded_reason,
        role_keys=role_keys,
        stat_var_count=stat_var_count,
        family_summed=holds_family_ref(frame, spec_id=ref.spec_id),
        table_facts=facts,
    )


async def _read_table_facts(
    frame: Frame, *, ref: FrameRef, claim: RowClaim, deadline: CallDeadline | None = None
) -> TableFacts | None:
    """`frame`'s `TableFacts` (`_table_facts_or_none`), read in a worker thread so the
    event loop keeps serving other calls. `claim` holds the frame's rows until that
    thread ends, even when the call is cancelled first.

    The read gets `TABLE_FACTS_BUDGET_S`, cut to what `deadline` leaves. A fetched
    frame's read ends `_MINT_RECORD_WRITE_RESERVE_S` before the mint record write's own
    bound, so the record write keeps that much whatever the read takes. A read past that budget gives
    `UNREAD_TABLE_FACTS`, which leave out the moves the facts guard, with one
    `NEXT_LINE_FACTS_SLOW` warning; a budget already spent before the read starts gives
    them with one `NEXT_LINE_FACTS_SKIPPED` warning, and starts no read."""
    budget_s = TABLE_FACTS_BUDGET_S
    if deadline is not None:
        budget_s = max(min(budget_s, deadline.remaining()), 0.0)
    fields = {"spec_id": ref.spec_id, "content_version": ref.content_version}
    if budget_s <= 0:
        logger.warning(NEXT_LINE_FACTS_SKIPPED, extra={JSON_FIELDS: fields})
        return UNREAD_TABLE_FACTS
    try:
        async with asyncio.timeout(budget_s):
            return await claim.hold_through(
                asyncio.to_thread(_table_facts_or_none, frame.table, ref=ref)
            )
    except TimeoutError:
        logger.warning(NEXT_LINE_FACTS_SLOW, extra={JSON_FIELDS: {**fields, "budget_s": budget_s}})
        return UNREAD_TABLE_FACTS


def _table_facts_or_none(table: pa.Table, *, ref: FrameRef) -> TableFacts | None:
    """`table_facts(table)`, or `None` with one `NEXT_LINE_FACTS_FAILED` warning when
    the read fails. The facts only feed the `Next:` line, so a frame they fail on is
    registered without them."""
    try:
        return table_facts(table)
    # The line is advice on a frame that already registered, so any fault reading its
    # facts gives no line and reaches no caller.
    except Exception as exc:
        logger.warning(
            NEXT_LINE_FACTS_FAILED,
            extra={
                JSON_FIELDS: {
                    "spec_id": ref.spec_id,
                    "content_version": ref.content_version,
                    "error": type(exc).__name__,
                }
            },
            exc_info=True,
        )
        return None


def recorded_stamp(columns: Iterable[str], stamp: str | None) -> str | None:
    """`stamp` as a frame minted with `columns` is named under (`frame_ref_for`) and its
    mint record keeps it: only a frame that asks for kinds is named by one."""
    return stamp if requests_kinds(columns) else None


def _ref_or_refusal(
    manifest: Manifest, *, options: Mapping[str, Any], stamp: str | None
) -> FrameRef | MaterialisationOutcome:
    """The reference this frame registers under (`frame_ref_for`, named under `stamp` and
    the digest of the requested artifact, `select_requested_artifact`), or the refused
    outcome for a manifest whose `spec_id`/`content_version` combination
    doesn't match `FrameRef`'s own pair shape.
    """
    try:
        return frame_ref_for(
            spec_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            columns=tuple(options.get("columns") or ()),
            groupby=options.get("groupby"),
            without_party_totals=options.get(WITHOUT_PARTY_TOTALS) is True,
            enrichment_stamp=stamp,
            artifact_digest=_requested_digest(manifest, options=options),
        )
    except ValidationError as exc:
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.upstream_response_unusable(
                detail="the manifest's spec_id/content_version did not match the pair shape "
                f"this service expects: {exc}"
            ),
        )


def _named_stamp(manifest: Manifest, *, options: Mapping[str, Any]) -> str | None:
    """The stamp a frame minted with `options` is named under (`frame_ref_for`): the
    `enrichment_stamp` of the artifact it is read from (`select_requested_artifact`),
    for a frame that asks for kinds (`recorded_stamp`). An artifact without one, such
    as a pinned file rendered under an earlier code index, names the frame unsalted.
    The canonical frame asks for no kinds."""
    artifact = select_requested_artifact(manifest, options=options)
    stamp = None if artifact is None else artifact.enrichment_stamp
    return recorded_stamp(options.get("columns") or (), stamp)


def _requested_digest(manifest: Manifest, *, options: Mapping[str, Any]) -> str | None:
    """The `artifact_digest` of the artifact a frame minted with `options` is read from
    (`select_requested_artifact`), or `None` when the manifest lists none."""
    artifact = select_requested_artifact(manifest, options=options)
    return None if artifact is None else artifact.artifact_digest


def _named_digest(manifest: Manifest, *, options: Mapping[str, Any], ref: FrameRef) -> str | None:
    """The digest `ref` is named by (`frame_ref_for`), which its mint record keeps: the
    requested artifact's for a rendering, and `None` for the version's canonical frame,
    which `ref` names by the manifest's own pair."""
    if ref == FrameRef(
        spec_id=manifest.definition.spec_id, content_version=manifest.content_version
    ):
        return None
    return _requested_digest(manifest, options=options)


def select_requested_artifact(
    manifest: Manifest, *, options: Mapping[str, Any]
) -> ArtifactEntry | None:
    """The artifact whose `rendering` equals the mint request's `options` under their
    normal form (`_normal_rendering`), else its incomplete twin
    (`is_incomplete_rendering`) whose `complete_rendering` does, or `None`.

    apis stores each artifact's `rendering` as the request's options with unset
    fields left out, `groupby.by` in the order sent (dfo-apis `render.artifact_rendering`),
    and a manifest lists every rendering stored under its pair: other callers' groupby
    sums and column selections sit beside the requested one, in no set order. Two
    orders of one `by` sum the same rows, and `frame_ref_for` names both by one pair, so
    they are matched as one rendering, an artifact rendered under the order sent first.
    A manifest whose own artifact has expired lists none that matches.

    apis links a file whose graph metadata read failed under its incomplete rendering,
    and lists it alone when no complete file of that rendering is linked. That file is
    read under its own digest (`frame_ref_for`), so its frame stays apart from a
    complete one, and `get_data` warns that its labels or types are incomplete.
    """
    exact = next((a for a in manifest.artifacts if a.rendering == options), None)
    if exact is not None:
        return exact
    wanted = _normal_rendering(options)
    return next(
        (a for a in manifest.artifacts if _normal_rendering(a.rendering) == wanted),
        None,
    ) or next(
        (
            a
            for a in manifest.artifacts
            if is_incomplete_rendering(a.rendering)
            and _normal_rendering(complete_rendering(a.rendering)) == wanted
        ),
        None,
    )


def _normal_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` with `groupby.by` sorted (`normal_groupby`), so two orders of one
    `by` compare equal. A `groupby` whose `by` is no list of names is kept as written."""
    groupby = rendering.get("groupby")
    if not isinstance(groupby, Mapping):
        return dict(rendering)
    try:
        return {**rendering, "groupby": normal_groupby(groupby)}
    except ValueError:
        return dict(rendering)


def is_incomplete_rendering(rendering: Mapping[str, Any]) -> bool:
    """Whether apis linked the file of `rendering` after a failed graph metadata read
    (apis' `render.incomplete_rendering`): `rendering` carries `metadata: "incomplete"`."""
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def complete_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` without its `metadata` member: the rendering a request for its file
    sends (apis' `render.complete_rendering`)."""
    return {key: value for key, value in rendering.items() if key != METADATA_KEY}


@dataclass
class _FetchProgress:
    """How many bare GETs a fetch has actually made so far.

    Mutable and passed by reference from `materialise_and_register` down through
    `_fetch_artifact_bytes` into `_fetch_artifact_bytes_uncapped`, rather than returned
    alongside the fetched bytes: `_fetch_artifact_bytes`'s own return shape (`bytes | None`)
    is what `data_mcp`'s and `harness`'s own test suites monkeypatch directly, and a
    `TimeoutError` cancelling the fetch coroutine mid-flight would lose a plain return
    value along with the cancelled frame anyway.
    """

    attempts: int = 0


async def _fetch_artifact_bytes(
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    link: str | None = None,
    transport: httpx2.AsyncBaseTransport | None,
    budget_s: float,
    progress: _FetchProgress,
) -> bytes | None:
    """Fetch one artifact's bytes under one wall-clock budget, or return `None`.
    `link` is the artifact's root-relative stable link when the caller has read it
    already, else `None`.

    A crossed deadline mid-sequence returns `None` (degraded), the same outcome as
    exhausting the GET attempts inside `_fetch_artifact_bytes_uncapped` -- never a raised
    `TimeoutError`. `progress.attempts` records the number of bare GET attempts actually
    made, whichever way this returns.
    """
    try:
        async with asyncio.timeout(budget_s):
            return await _fetch_artifact_bytes_uncapped(
                subject_id=subject_id,
                content_version=content_version,
                artifact_digest=artifact_digest,
                link=link,
                transport=transport,
                progress=progress,
            )
    except TimeoutError:
        logger.warning(
            "materialise_and_register: artifact fetch for %s/%s exceeded the %.1fs budget "
            "after %d GET attempt(s)",
            subject_id,
            content_version,
            budget_s,
            progress.attempts,
        )
        return None


async def _fetch_artifact_bytes_uncapped(
    *,
    subject_id: str,
    content_version: str,
    artifact_digest: str,
    link: str | None,
    transport: httpx2.AsyncBaseTransport | None,
    progress: _FetchProgress,
) -> bytes | None:
    """One `artifact_link` call for the artifact's download link, unless `link` is
    given -- that function already retries internally against apis' snapshot
    route, so it is called once here, never wrapped in a second retry loop -- then up
    to `_ARTIFACT_GET_ATTEMPTS` GETs on the link through `UpstreamClient.stream_link`,
    which sends the ID token to apis only and follows its 302 to a freshly signed
    object-store URL. An ID token that cannot be minted fails an attempt as a
    transport error does. A `410` from the link (`_ARTIFACT_GONE_STATUS`) ends the
    fetch at once, since retrying cannot bring the artifact back; any other GET
    failure retries the link, which signs a new URL each time. `progress` is
    incremented once per GET actually attempted, whatever its outcome.

    `artifact_link` is imported here, not at module level: `data_mcp.artifact_resource`
    itself imports `_SPEC_ID_PATTERN` from `data_mcp.get_data_tool`, which imports
    `materialise_and_register` from this module -- a module-level import here would be
    circular. Deferred to first call, well after both modules have finished loading.
    """
    from data_mcp.artifact_resource import artifact_link  # noqa: PLC0415

    if link is None:
        try:
            link = await artifact_link(subject_id, content_version, artifact_digest)
        except ResourceError as exc:
            logger.warning(
                "materialise_and_register: could not read the artifact link for %s/%s: %s",
                subject_id,
                content_version,
                exc,
            )
            return None

    logger.info(
        "materialise_and_register: fetching artifact bytes for %s/%s", subject_id, content_version
    )
    upstream = get_client()
    for attempt in range(1, _ARTIFACT_GET_ATTEMPTS + 1):
        try:
            async with upstream.stream_link(
                link, timeout_s=_ARTIFACT_GET_TIMEOUT_S, transport=transport
            ) as response:
                status = response.status_code
                body = await response.aread() if response.is_success else None
        except httpx2.TransportError as exc:
            progress.attempts += 1
            logger.warning(
                "materialise_and_register: GET attempt %d/%d for %s/%s failed: %s",
                attempt,
                _ARTIFACT_GET_ATTEMPTS,
                subject_id,
                content_version,
                exc,
            )
            if attempt < _ARTIFACT_GET_ATTEMPTS:
                await asyncio.sleep(_ARTIFACT_GET_BACKOFF_S)
            continue
        progress.attempts += 1
        if body is not None:
            return body
        if status == _ARTIFACT_GONE_STATUS:
            logger.warning(
                "materialise_and_register: the link for %s/%s answered %d; not retrying",
                subject_id,
                content_version,
                status,
            )
            return None
        logger.warning(
            "materialise_and_register: GET attempt %d/%d for %s/%s returned status %d",
            attempt,
            _ARTIFACT_GET_ATTEMPTS,
            subject_id,
            content_version,
            status,
        )
        if attempt < _ARTIFACT_GET_ATTEMPTS:
            await asyncio.sleep(_ARTIFACT_GET_BACKOFF_S)
    logger.warning(
        "materialise_and_register: exhausted %d GET attempt(s) for %s/%s",
        _ARTIFACT_GET_ATTEMPTS,
        subject_id,
        content_version,
    )
    return None


def _parquet_footer(data: bytes) -> tuple[int, tuple[str, ...]]:
    """The artifact's row count and column names, read from its own Parquet footer only --
    never materialising row data, so an oversized artifact is bounded before any row is
    actually parsed. Raises `pyarrow.ArrowException` for bytes that aren't a valid or
    complete Parquet file; the caller (`materialise_and_register`) maps that to a refusal
    rather than letting it escape."""
    parquet = pq.ParquetFile(io.BytesIO(data))
    return parquet.metadata.num_rows, tuple(parquet.schema_arrow.names)


def _kind_columns_refusal(columns: Sequence[str], *, frame: str) -> ToolRefusal | None:
    """The `upstream_response_unusable` of `frame`, which names where the frame came from,
    when its `columns` hold a flow party role (`FLOW_PARTY_ROLE_COLUMNS`) without its
    `{role}_party_kind` column: a frame that would serve every group total beside its
    parties. `None` when every flow party role column has its kinds."""
    held = set(columns)
    lacking = sorted(
        role for role in FLOW_PARTY_ROLE_COLUMNS & held if kind_column(role) not in held
    )
    if not lacking:
        return None
    return ToolRefusal.upstream_response_unusable(
        detail=f"{frame} lacks the party kind "
        f"columns for {' and '.join(lacking)}, so it would serve every group total beside its "
        "parties"
    )


_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECONDS_PER_DAY = 86_400_000_000

# How many of each temporal type's stored integers make up one day.
_TICKS_PER_DAY = {"s": 86_400, "ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}


def _time_period_text(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """`time_period` as `build_frame_from_arrow` reads it: text. A `date32`/`date64`
    column becomes `YYYY-MM-DD`, and a `timestamp` column its date portion, taken in
    the column's own time zone when it has one. Any other column passes through
    unchanged, so a string column (the common case for a real fetched artifact) is
    untouched and a malformed one is left for `build_frame_from_arrow` to refuse.

    Each distinct value is converted once with Python's `datetime` and `zoneinfo`
    from its stored integer, so a date outside `0001-01-01` to `9999-12-31` refuses
    `invalid_time_period`. Arrow's own casts are not used: a timestamp to `date32`
    cast wraps a day count past 32 bits to a wrong date, and its time zone rules
    stop applying daylight saving after 2037.
    """
    data_type = column.type
    if pa.types.is_timestamp(data_type):
        ticks_per_day = _TICKS_PER_DAY[data_type.unit]
        zone = _zone(data_type.tz) if data_type.tz is not None else None
    elif pa.types.is_date32(data_type):
        ticks_per_day, zone = 1, None
    elif pa.types.is_date64(data_type):
        ticks_per_day, zone = _TICKS_PER_DAY["ms"], None
    else:
        return column
    encoded = array_kernel("dictionary_encode", column.combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    ticks = encoded.dictionary.cast(pa.int32() if pa.types.is_date32(data_type) else pa.int64())
    dates = [
        _date_text(tick * _MICROSECONDS_PER_DAY // ticks_per_day, zone)
        for tick in ticks.to_pylist()
    ]
    return array_kernel("take", pa.array(dates, type=pa.string()), encoded.indices)


def _zone(name: str) -> tzinfo:
    """The time zone an Arrow timestamp type names: a fixed `+HH:MM` offset or an
    IANA zone. One that names neither refuses `invalid_time_period`."""
    try:
        if name[:1] in "+-":
            zone = datetime.strptime(name, "%z").tzinfo
            assert zone is not None
            return zone
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise FrameError(
            "invalid_time_period", f"time_period's time zone {name!r} is not known"
        ) from exc


def _date_text(microseconds: int, zone: tzinfo | None) -> str:
    """The `YYYY-MM-DD` date of the instant `microseconds` after the Unix epoch, in
    `zone` or in UTC, or a refusal when it falls outside Python's `date` range."""
    try:
        moment = _UTC_EPOCH + timedelta(microseconds=microseconds)
        if zone is not None:
            moment = moment.astimezone(zone)
    except OverflowError as exc:
        raise FrameError(
            "invalid_time_period",
            f"time_period is outside 0001-01-01 to 9999-12-31: {microseconds} "
            "microseconds from the Unix epoch",
        ) from exc
    return moment.date().isoformat()


def _value_numbers(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """`value` as `build_frame_from_arrow` reads it: an integer or floating column.
    A decimal column becomes `float64` through Python's `float(Decimal)`, applied once
    per distinct value, because Arrow's own decimal-to-double cast is not correctly
    rounded. A null stays null for `build_frame_from_arrow` to refuse. Any other column
    passes through unchanged.
    """
    if not pa.types.is_decimal(column.type):
        return column
    encoded = array_kernel("dictionary_encode", column.combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    floats = pa.array([float(cell) for cell in encoded.dictionary.to_pylist()], type=pa.float64())
    return array_kernel("take", floats, encoded.indices)


def _check_unit_requests(column: pa.ChunkedArray) -> None:
    """Refuse a struct `unit` column whose requests fail `validate_unit_request` when
    every struct field counts as a member, a null one included.

    A struct column carries `{currency, prices, base_year}` with every field on every
    row, so a current-price unit arrives with a null `base_year`; its null fields are
    dropped before the check, as `build_frame_from_arrow` drops them, so it passes. A struct
    in the frame's own tagged form (`ref`, `request`, `composed`), a current-price unit
    with a base year, or one with no currency is refused `invalid_unit`. Each distinct value is
    checked once. A text or null column passes.
    """
    if not pa.types.is_struct(column.type):
        return
    values = column.combine_chunks()
    for request in values.take(unit_codes(values).first_rows).to_pylist():
        if request is not None:
            validate_unit_request(
                {key: value for key, value in request.items() if value is not None}
            )


# The recipe layout, whose converted-unit struct also holds `recipe` and
# `deflation_basis`. Arrow drops a struct key its type lacks, so decoding into the
# default layout would lose a cell's deflation basis. `build_frame_from_arrow`
# conforms the column back to the default layout when no cell carries either member.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def _tagged_unit_from_text(text: object, *, composed: bool) -> object:
    """One text `unit` cell as the value of the frame's tagged unit struct.

    apis writes a text `unit` column (`materialise.formats._cell_text`): a unit ref
    as its own text, and a converted or composed unit as the JCS text of its
    `as_json` object. A unit ref never starts with `{`, so a cell that does is an
    object. It must parse as JSON, which makes it an object, and the grammar's
    `unit_cell_from_json` must read it, so Arrow never drops an unknown member or fails
    on a mistyped one while building the struct. A composed unit (`{numerator,
    denominator}`) is accepted only when `composed` is set, for a frame the analysis
    runner computed. Otherwise it is refused `invalid_unit`, since an artifact apis
    mints holds none.
    """
    if text is None:
        return None
    cell = cast(str, text)
    if cell.startswith("{"):
        try:
            unit = unit_cell_from_json(json.loads(cell))
        except json.JSONDecodeError as exc:
            raise FrameError(
                "schema_violation", f"unit text {cell[:80]!r} is not a JSON unit object"
            ) from exc
        if not isinstance(unit, UnitRequest) and not (composed and isinstance(unit, ComposedUnit)):
            raise FrameError(
                "invalid_unit", f"unit text {cell[:80]!r} is not a converted-unit object"
            )
    else:
        unit = unit_cell_from_json(cell)
    return unit_cell_array(unit, 1)[0].as_py()


def _with_text_units_decoded(table: pa.Table, *, composed: bool) -> pa.Table:
    """`table` with a text `unit` column decoded into the frame's tagged unit struct
    (`_tagged_unit_from_text`, composed units accepted under `composed`), each distinct
    cell once. A table without a `unit` column, or with a struct or null one, is
    returned unchanged."""
    if UNIT_COLUMN not in table.schema.names:
        return table
    index = table.schema.get_field_index(UNIT_COLUMN)
    column_type = table.schema.field(index).type
    if not (pa.types.is_string(column_type) or pa.types.is_large_string(column_type)):
        return table
    decoded = map_units(
        table.column(index),
        partial(_tagged_unit_from_text, composed=composed),
        result_type=_UNIT_TYPE,
    )
    return table.set_column(index, UNIT_COLUMN, decoded)


def observed_shape(frame: Frame) -> tuple[tuple[str, ...], int]:
    """`frame`'s role columns and its distinct `stat_var` count.

    The role columns are every column outside `_RESERVED_COLUMNS`, in the order
    `grammar.derive_columns` gives them, which is `normalize_role_keys`' sorted order.
    An analysis-mcp verb's result declares the same pair as `role_keys` and
    `stat_var_count` (`analysis_mcp.result.VerbResult`)."""
    role_keys = tuple(column for column in frame.columns if column not in _RESERVED_COLUMNS)
    return role_keys, len(frame.table.column(STAT_VAR_COLUMN).unique())


def table_facts(table: pa.Table) -> TableFacts:
    """The `TableFacts` of `table`, whatever encoding its columns take: a dictionary-encoded
    column reads as its values, and a non-string enrichment or `time_period` column as
    its cells cast to text, so a `{role}_party_whole` of booleans reads `true` and `false`.
    Raises `pyarrow.ArrowException` for a column no cast turns into text."""
    return TableFacts(
        pooling_refused=pooling_refused_by_role(table),
        calendar_years=_calendar_years(table),
        facets_uniform=_facets_uniform(table),
        period_count=_period_count(table),
        growth_ends=_growth_ends(table),
    )


def pooling_refused_by_role(table: pa.Table) -> dict[str, bool]:
    """For each typed role `table` holds, whether the verb layer refuses
    `place_levels_mixed` when it pools or ranks the role's several values.

    One value alone never refuses. Where the columns settle the verdict
    (`common.place_type.pooling_refused_by_columns`), it is theirs: a flow party role
    without its kind column refuses, and a place role without its type column passes.
    Otherwise a place role (`observationAbout`) refuses when its places share no level
    of `PLACE_LEVELS`, an untyped place included, and a flow party role refuses when a
    kind cell names no kind, when the role holds totals alone and not all of them
    whole, or when a whole total sits beside members.

    The verdict is stricter than the engine's (`dfo_analysis_engine.engine.common`) in
    four places, so a move it allows the engine runs, and a few the engine would run are
    not offered. The engine checks a place role's levels within each period a per-period
    rank ranks in, and this checks the whole frame. The engine refuses a whole total beside
    members only when the total may hold one of them (no class, or a member of its class
    or of none), and this refuses any whole total beside members. The engine leaves out
    totals beside members when the frame has no whole column, and this refuses them. The
    engine ranks a role of totals alone, and this refuses it unless every total is whole.
    """
    names = set(table.schema.names)
    refused: dict[str, bool] = {}
    for role in TYPED_ROLES:
        if role not in names:
            continue
        if len(array_kernel("unique", table.column(role))) <= 1:
            refused[role] = False
        elif (by_columns := pooling_refused_by_columns(role, names)) is not None:
            refused[role] = by_columns
        elif role in PARTY_ROLES:
            refused[role] = _party_pooling_refused(table, role, names)
        else:
            types = _text(array_kernel("unique", table.column(type_column(role))))
            cells = [cell or UNTYPED for cell in array_kernel("unique", types).to_pylist()]
            shared = frozenset.intersection(*(levels_of(cell) for cell in cells)) & PLACE_LEVELS
            refused[role] = not shared
    return refused


# The `{role}_party_kind` cell of a total (`dfo_analysis_engine.place_type.PartyKind`).
_TOTAL_KIND = "total"


def _party_pooling_refused(table: pa.Table, role: str, names: set[str]) -> bool:
    """`pooling_refused_by_role`'s verdict on a party role of several parties that
    carries its kind column."""
    kind_cells = _text(table.column(kind_column(role)))
    present = set(array_kernel("unique", kind_cells).to_pylist())
    if not present <= PARTY_KINDS:
        return True
    if _TOTAL_KIND not in present:
        return False
    whole = whole_column(role)
    if whole not in names:
        return True
    is_total = call_kernel("equal", kind_cells, pa.scalar(_TOTAL_KIND, kind_cells.type))
    totals = _text(table.column(whole).filter(is_total))
    wholes = set(array_kernel("unique", totals).to_pylist())
    if present == {_TOTAL_KIND}:
        return wholes != {WHOLE_CELL}
    return WHOLE_CELL in wholes


def _text[A: (pa.Array, pa.ChunkedArray)](cells: A) -> A:
    """`cells` as text: a dictionary's values, and any other type cast to `string`."""
    if pa.types.is_dictionary(cells.type):
        cells = cells.cast(cells.type.value_type)
    if pa.types.is_string(cells.type) or pa.types.is_large_string(cells.type):
        return cells
    return cells.cast(pa.string())


_CALENDAR_YEAR = f"^{CALENDAR_YEAR.pattern}$"


def _calendar_years(table: pa.Table) -> bool:
    """Whether every `time_period` cell of `table` is a calendar year, such as `2024`."""
    if TIME_PERIOD_COLUMN not in table.schema.names:
        return False
    periods = table.column(TIME_PERIOD_COLUMN)
    if periods.null_count:
        return False
    distinct = _text(array_kernel("unique", periods))
    matched = array_kernel("match_substring_regex", distinct, pattern=_CALENDAR_YEAR)
    return bool(len(distinct)) and matched.false_count == 0


def _period_count(table: pa.Table) -> int | None:
    """How many distinct `time_period` cells `table` holds, or `None` when it has no
    such column or a cell is null."""
    if TIME_PERIOD_COLUMN not in table.schema.names:
        return None
    periods = table.column(TIME_PERIOD_COLUMN)
    if periods.null_count:
        return None
    return len(array_kernel("unique", periods))


# Joins an entity's role cells into one key; no role cell holds it.
_KEY_SEPARATOR = "\x1f"


def _growth_ends(table: pa.Table) -> tuple[str, frozenset[str]] | None:
    """The first `time_period` cell of `table`, the least as text, and the cells in
    which some entity holding rows in the first also holds rows. An entity is one value
    of every role column (`common.place_type.role_columns`); a frame of none is one
    entity. `None` without a `time_period` column or with a null cell in it."""
    if TIME_PERIOD_COLUMN not in table.schema.names:
        return None
    periods = _text(table.column(TIME_PERIOD_COLUMN)).combine_chunks()
    if periods.null_count or not len(periods):
        return None
    first = cast("pa.Scalar", call_kernel("min", periods)).as_py()
    roles = role_columns([c for c in table.schema.names if c not in _RESERVED_COLUMNS])
    if roles:
        cells = [_text(table.column(role)).combine_chunks() for role in roles]
        keys = array_kernel(
            "binary_join_element_wise",
            *cells,
            _KEY_SEPARATOR,
            null_handling="replace",
            null_replacement="",
        )
        at_first = array_kernel("equal", periods, first)
        starting = array_kernel("unique", array_kernel("filter", keys, at_first))
        periods = array_kernel("filter", periods, array_kernel("is_in", keys, value_set=starting))
    return first, frozenset(array_kernel("unique", periods).to_pylist())


def _facets_uniform(table: pa.Table) -> bool | None:
    """Whether the rows declare at most one provenance and one measurementMethod, or
    `None` when a facet column is missing. A null cell declares none, as the engine's
    `_resolve_facets` reads it: one declared value beside nulls passes there."""
    names = table.schema.names
    if not all(column in names for column in FACET_IDENTITY_COLUMNS):
        return None
    return all(
        len(array_kernel("drop_null", _text(array_kernel("unique", table.column(column))))) <= 1
        for column in FACET_IDENTITY_COLUMNS
    )


def holds_family_ref(frame: Frame, *, spec_id: str) -> bool:
    """Whether `frame`'s `stat_var` column holds the family ref `dcid:<spec_id>`.

    apis writes that ref only on the series of a `groupby` that summed the family's
    StatVars (`datasets_api.render`), so it marks a summed frame whatever the version's
    description or warnings say."""
    return pc.index(frame.table.column(STAT_VAR_COLUMN), f"dcid:{spec_id}").as_py() >= 0


def frame_from_parquet_bytes(data: bytes, *, composed_units: bool = False) -> Frame:
    """Parse `data` (a whole Parquet file's bytes) into a `Frame`.

    `role_keys` is every column name in the table's own schema minus the grammar's
    reserved set (`_RESERVED_COLUMNS`) -- whatever entity/geography roles this dataset's
    shape declares. `status` is reserved and `build_frame_from_arrow` refuses it if the
    table carries it at all, so it is dropped here. Raises `FrameError` for a genuinely
    malformed artifact, `pyarrow.ArrowException` for bytes that aren't a valid or
    complete Parquet file, and `KeyError` for a Parquet file missing `time_period` or
    `value`; the caller (`materialise_and_register`) maps all three to a refusal rather
    than letting any escape. A malformed artifact is refused whatever its row count: a
    zero-row file missing `stat_var` or `time_period`, or typing a role, `time_period` or
    `unit` column as an integer, is refused like a populated one.

    A text `unit` column holds unit refs and converted units as JCS object text, each
    decoded into the frame's own unit cell (`_with_text_units_decoded`). A frame the
    analysis runner computed can hold a composed unit too, the JCS text of its
    `{numerator, denominator}` object, which `composed_units` accepts. A minted artifact
    holds none, so it is refused `invalid_unit` by default.

    A `{role}_type` column, or a party's `{role}_party_kind`, `{role}_party_class` or
    `{role}_party_whole` column (`dfo_analysis_engine.place_type.enrichment_columns`), which
    `get_data(place_types=True)` asks for, is a role key too, with each empty cell
    written `UNTYPED` (`_with_untyped_places`).
    """
    table = _with_untyped_places(pq.read_table(io.BytesIO(data)))
    role_keys = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    time_period = _time_period_text(table.column(TIME_PERIOD_COLUMN))
    value = _value_numbers(table.column(VALUE_COLUMN))
    table = table.set_column(
        table.schema.get_field_index(TIME_PERIOD_COLUMN), TIME_PERIOD_COLUMN, time_period
    )
    table = table.set_column(table.schema.get_field_index(VALUE_COLUMN), VALUE_COLUMN, value)
    if UNIT_COLUMN in table.schema.names:
        _check_unit_requests(table.column(UNIT_COLUMN))
    table = _with_text_units_decoded(_with_null_optionals_as_text(table), composed=composed_units)
    if STATUS_COLUMN in table.schema.names:
        table = table.drop_columns(STATUS_COLUMN)
    return build_frame_from_arrow(table, role_keys=role_keys)


def _with_untyped_places(table: pa.Table) -> pa.Table:
    """`table` with each empty or null cell of every enrichment column of a role it
    carries (`dfo_analysis_engine.place_type.enrichment_role`) written as `dfo_analysis_engine.place_type.UNTYPED`.

    apis leaves the cell empty for a place its graph holds no type for, for a party it
    declares no kind for, and in the class column of a total holding parties of more than
    one class, and `build_frame_from_arrow` refuses an empty role cell. A column typed null holds no value at all. A column of another type is left
    unchanged, for `build_frame_from_arrow` to refuse.
    """
    roles = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    for name in roles:
        if enrichment_role(name, roles=roles) is None:
            continue
        index = table.schema.get_field_index(name)
        column = table.column(index).combine_chunks()
        if pa.types.is_null(column.type):
            table = table.set_column(index, name, pa.array([UNTYPED] * len(column), pa.string()))
            continue
        if not pa.types.is_string(column.type) and not pa.types.is_large_string(column.type):
            continue
        empty = array_kernel(
            "or_kleene",
            array_kernel("is_null", column),
            array_kernel("equal", column, pa.scalar("", type=column.type)),
        )
        filled = array_kernel("if_else", empty, pa.scalar(UNTYPED, type=column.type), column)
        table = table.set_column(index, name, filled)
    return table


_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})


def _with_null_optionals_as_text(table: pa.Table) -> pa.Table:
    """`table` with each optional column (`unit` and the facet identity columns) whose
    rows are all null, in a populated table, retyped as a null string column.

    `build_frame_from_arrow` accepts a text or null-typed optional column but refuses
    any other type, even when every cell is null; a writer that emits such a column
    as `float64`, a list of nulls, or a struct means "absent". Only a struct `unit`
    column keeps its type (it is the converted-unit type), and a zero-row column keeps
    its type too so a malformed type still refuses.
    """
    for index, field in enumerate(table.schema):
        column = table.column(index)
        if (
            field.name in _OPTIONAL_COLUMNS
            and len(column) > 0
            and column.null_count == len(column)
            and not (field.name == UNIT_COLUMN and pa.types.is_struct(field.type))
        ):
            table = table.set_column(index, field.name, pa.nulls(len(column), pa.string()))
    return table
