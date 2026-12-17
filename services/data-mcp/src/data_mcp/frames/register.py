"""Registers a dataset version's frames in the shared materialisation store under
their frame references, the step that closes the gap between a `get_data` read and an
analysis-mcp verb's own `frame_ref` resolution.

`register_canonical` registers a version's canonical frame under the version's own
pair once its rows mint that pair's `content_version`, and `register_rendering` stores
a rendering the caller built from it under the rendering's own pair. Both serve
`data_mcp.get_data.version_path`, which writes no mint record.
`verify_parse_and_register` checks, parses and stores a fetched artifact's bytes, as the
frame benchmark (`packages/common/benchmarks/bench_frames.py`) times it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import pyarrow as pa
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import normal_groupby
from common.materialisation.store import (
    FrameExpired,
    FrameIntegrityError,
    FrameTooLarge,
    MaterialisationStore,
)
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from common.service.row_budget import RowBudgetExhausted, RowClaim, row_budget
from dfo_frame_grammar import Frame, FrameError, frame_sha256, mint_content_version

from data_mcp.frames.fetch import (
    kind_columns_refusal,
    parquet_footer,
)
from data_mcp.frames.parse import frame_from_parquet_bytes, holds_family_ref, observed_shape
from data_mcp.get_data.manifest import ArtifactEntry, Manifest
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.settings import Settings
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S

logger = logging.getLogger(__name__)

__all__ = [
    "DegradedReason",
    "LoadBytes",
    "MaterialisationOutcome",
    "register_canonical",
    "register_rendering",
]


# Seconds of a caller's deadline the fetch leaves unspent, for the digest check,
# parse and store write after it.
_STORE_WRITE_RESERVE_S = 10.0

# The least fetch budget worth starting a fetch with. The store read must end with
# this plus `_STORE_WRITE_RESERVE_S` still left, so the fetch after a read that runs
# out still gets at least this much.
_MIN_FETCH_BUDGET_S = 5.0

# Seconds of a caller's deadline the store write leaves unspent, for the caller's
# rendering of its result.
_AFTER_WRITE_RESERVE_S = 3.0


# apis marks the rendering of a file it rendered after a failed graph metadata read with
# `metadata: "incomplete"` (apis' `render.incomplete_rendering`). No request sends it.
METADATA_KEY = "metadata"
METADATA_INCOMPLETE = "incomplete"


# Why a `"degraded"` outcome holds no confirmed frame. `"fetch"`: the store answered
# with a miss and the artifact bytes were not fetched. `"store_unchecked"`: the store
# read ran out of deadline, so the frame may be held, and the bytes were not fetched.
# `"store_write"`: the bytes were fetched and parsed but the store write did not
# finish before the deadline.
DegradedReason = Literal["fetch", "store_unchecked", "store_write"]


@dataclass(frozen=True, kw_only=True)
class MaterialisationOutcome:
    """The result of one registration.

    `attempts` counts the bare link GET attempts actually made: `0` on the
    already-held no-op path, `1` on an ordinary successful fetch or a refusal reached
    before any GET. A `"degraded"` outcome's own count is however many GET attempts
    actually landed before the fetch gave up -- anywhere from `0` (a link lookup failure or a
    timeout before the first GET completed) up to the loader's own attempt ceiling (every attempt
    exhausted), never assumed to be the ceiling. `refusal` is set only when
    `status == "refused"`, and `degraded_reason` only when `status == "degraded"`. A
    `"store_write"` degrade's worker thread may still land the write. `role_keys` and
    `stat_var_count` are the frame's own role columns and distinct StatVars
    (`observed_shape`), and `family_summed` whether its `stat_var` column holds the
    family ref `dcid:<spec_id>` (`holds_family_ref`), all three set whenever this call
    read the held frame or parsed the fetched one: on every `"registered"` outcome and
    on a `"store_write"` degrade. `frame_ref` is the reference the frame is held under
    (`frame_ref_for`), set on every outcome but a refusal. The outcome holds no
    reference to the frame itself, so the frame's rows are freed when the row claim they
    were read under ends.
    """

    status: Literal["registered", "degraded", "refused"]
    attempts: int
    refusal: ToolRefusal | None = None
    degraded_reason: DegradedReason | None = None
    role_keys: tuple[str, ...] | None = None
    stat_var_count: int | None = None
    family_summed: bool | None = None
    frame_ref: FrameRef | None = None


# Reads the canonical frame's bytes on a store miss, given the seconds the fetch may take
# and the reason a failed fetch degrades with: the bytes, checked against whatever names
# them, or the outcome that ends the call.
type LoadBytes = Callable[[float, DegradedReason], Awaitable[bytes | MaterialisationOutcome]]
# Called with a frame a registration read or parsed, while its rows are claimed.
type OnFrame = Callable[[Frame], None]


async def register_canonical(
    ref: FrameRef,
    *,
    load_bytes: LoadBytes,
    verify: Callable[[str], ToolRefusal | None],
    trace: Callable[[str], MaterialisationTrace],
    settings: Settings,
    writer: str,
    deadline: CallDeadline | None,
    kinds_asked: bool = False,
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome:
    """Register the canonical frame held under `ref`, or report why it could not.

    The one registration of a version's canonical frame, for a `/v2` version read
    (`data_mcp.get_data.version_path`). The store is read first (`_check_store`), and a
    held pair passing every check that read makes is a no-op, so repeated reads of one
    frame fetch it once. With `Settings.frame_store_verify_content_version` on, a held
    frame's rows are hashed too and checked with `verify`, and a held frame `verify`
    refuses refuses `frame_integrity_failed`, so a stored object that is not the
    version's rows is never served. On a miss `load_bytes` is called with the fetch budget
    (`_fetch_budget`) and the reason a failed fetch degrades with.
    The bytes are bounded by their footer, claimed from the row budget, decoded in the
    canonical layout, and hashed (`frame_sha256`). `verify` takes that hash and answers
    the refusal of a frame that is not the one `ref` names, or `None`; `trace` takes it
    and answers the trace the frame is stored with. An exception `load_bytes` raises
    propagates.

    No mint record is written: the trace names the version
    (`MaterialisationTrace.v2_version`), which `holder.version_of` reads, and no version
    1 route serves the pair a record would send it to. `kinds_asked` checks that every
    flow party role column the frame holds has its `{role}_party_kind` column
    (`data_mcp.frames.fetch.kind_columns_refusal`).
    `on_frame` is called with the frame whenever this call reads the held one or parses
    the fetched one, while its rows are still claimed.
    """
    store = get_store()
    held_rows: list[str] = []

    def read_held(frame: Frame) -> None:
        if settings.frame_store_verify_content_version:
            held_rows.append(frame_sha256(frame))
        if on_frame is not None:
            on_frame(frame)

    checked = await _check_store(
        store,
        ref,
        max_frame_rows=settings.max_frame_rows,
        deadline=deadline,
        on_frame=read_held,
    )
    if held_rows and verify(held_rows[-1]) is not None:
        outcome = MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.frame_integrity_failed(
                spec_id=ref.spec_id,
                content_version=ref.content_version,
                reason="the stored frame's rows are not the rows its version names",
            ),
        )
    elif isinstance(checked, MaterialisationOutcome):
        outcome = _held_kinds_checked(checked, spec_id=ref.spec_id, kinds_asked=kinds_asked)
    else:
        outcome = await _load_and_put(
            ref,
            load_bytes=load_bytes,
            verify=verify,
            trace=trace,
            failure_reason=checked,
            settings=settings,
            writer=writer,
            store=store,
            deadline=deadline,
            kinds_asked=kinds_asked,
            on_frame=on_frame,
        )
    return _kinds_read(outcome, ref=ref, kinds_asked=kinds_asked)


async def register_rendering(
    frame: Frame,
    *,
    ref: FrameRef,
    trace: MaterialisationTrace,
    writer: str,
    deadline: CallDeadline | None,
) -> MaterialisationOutcome:
    """Store `frame`, a rendering the caller built from a registered canonical frame,
    under its own pair `ref`, or report why it could not.

    The frame's rows are claimed from the row budget for the write, a claim that does not
    fit refuses `service_unavailable`, and the write ends by the deadline a canonical
    write keeps (`_write_deadline`). No mint record is written: `trace` names the
    version the rendering was read from.

    `register_canonical` cannot store a rendering: it loads bytes and decodes them in
    the canonical layout, which refuses a rendering's added columns, and its `verify`
    and record name the version's canonical pair, whose rows hash differs from a
    rendering's. A rendering is built in memory from the canonical frame that call
    read (`data_mcp.get_data.version_path.with_place_types`), so there are no bytes
    to load."""
    try:
        claim = row_budget().claim(frame.num_rows)
    except RowBudgetExhausted as exc:
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.row_budget_full(
                requested=exc.requested, free=exc.free, max_rows=exc.max_rows
            ),
        )
    with claim:
        outcome = await _put(
            frame,
            ref=ref,
            trace=trace,
            writer=writer,
            store=get_store(),
            claim=claim,
            write_deadline=_write_deadline(deadline),
        )
    return replace(outcome, frame_ref=ref) if outcome.status != "refused" else outcome


async def _load_and_put(
    ref: FrameRef,
    *,
    load_bytes: LoadBytes,
    verify: Callable[[str], ToolRefusal | None],
    trace: Callable[[str], MaterialisationTrace],
    failure_reason: DegradedReason,
    settings: Settings,
    writer: str,
    store: MaterialisationStore,
    deadline: CallDeadline | None,
    kinds_asked: bool,
    on_frame: OnFrame | None,
) -> MaterialisationOutcome:
    """`register_canonical` after a store miss: load, bound, claim, decode, verify, put."""
    budget_s = _fetch_budget(settings, ref=ref, deadline=deadline)
    if budget_s is None:
        return MaterialisationOutcome(status="degraded", attempts=0, degraded_reason=failure_reason)
    loaded = await load_bytes(budget_s, failure_reason)
    if isinstance(loaded, MaterialisationOutcome):
        return loaded
    claim = _claimed_rows(loaded, ref=ref, settings=settings, kinds_asked=kinds_asked)
    if isinstance(claim, MaterialisationOutcome):
        return claim
    with claim:
        return await _put_canonical(
            loaded,
            ref=ref,
            verify=verify,
            trace=trace,
            writer=writer,
            store=store,
            claim=claim,
            write_deadline=_write_deadline(deadline),
            on_frame=on_frame,
        )


def _kinds_read(
    outcome: MaterialisationOutcome, *, ref: FrameRef, kinds_asked: bool
) -> MaterialisationOutcome:
    """`outcome` with `ref` set, or the refusal it ends in.

    A call that asked for the kinds refuses `service_unavailable` with a wait when the
    frame's columns were never read (a `"fetch"` or `"store_unchecked"` degrade)."""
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
    return replace(outcome, frame_ref=ref)


def _fetch_budget(
    settings: Settings, *, ref: FrameRef, deadline: CallDeadline | None
) -> float | None:
    """The seconds a fetch may take: `settings.artifact_fetch_budget_s`, cut to what
    `deadline` leaves once `_STORE_WRITE_RESERVE_S` is held back, or `None` when that is
    under `_MIN_FETCH_BUDGET_S` and the fetch is not started."""
    budget_s = settings.artifact_fetch_budget_s
    if deadline is None:
        return budget_s
    budget_s = min(budget_s, deadline.remaining() - _STORE_WRITE_RESERVE_S)
    if budget_s >= _MIN_FETCH_BUDGET_S:
        return budget_s
    logger.warning(
        "only %.1fs of deadline left to fetch %s/%s; not starting the fetch",
        budget_s,
        ref.spec_id,
        ref.content_version,
    )
    return None


def _write_deadline(deadline: CallDeadline | None) -> CallDeadline | None:
    """The deadline a frame write ends by, leaving the caller its own."""
    if deadline is None:
        return None
    return deadline.reserving(_AFTER_WRITE_RESERVE_S)


def _mints_content_version(ref: FrameRef) -> Callable[[str], ToolRefusal | None]:
    """The `verify` of a v1 canonical frame: its rows must mint `ref.content_version`, so
    the frame held under an apis service pair is the one its token names."""

    def verify(rows_sha256: str) -> ToolRefusal | None:
        minted = mint_content_version(frame_sha256=rows_sha256)
        if minted == ref.content_version:
            return None
        logger.warning(
            "the canonical frame of %s/%s re-mints %s",
            ref.spec_id,
            ref.content_version,
            minted,
        )
        return ToolRefusal.upstream_response_unusable(
            detail=f"the canonical frame of {ref.spec_id} hashes to {minted!r}, "
            f"not to its content_version {ref.content_version!r}"
        )

    return verify


def _held_kinds_checked(
    checked: MaterialisationOutcome, *, spec_id: str, kinds_asked: bool
) -> MaterialisationOutcome:
    """`checked`, the outcome the store read settled on, or the refusal of a held frame of
    `spec_id` that lacks a flow party role's kind column when the call asked for the kinds
    (`data_mcp.frames.fetch.kind_columns_refusal`), read off the columns the frame was read back
    with."""
    if not kinds_asked or checked.role_keys is None:
        return checked
    refusal = kind_columns_refusal(
        checked.role_keys, frame=f"the frame this service holds for {spec_id}"
    )
    if refusal is None:
        return checked
    return MaterialisationOutcome(status="refused", attempts=0, refusal=refusal)


async def _check_store(
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    max_frame_rows: int,
    deadline: CallDeadline | None,
    on_frame: OnFrame | None = None,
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
    `on_frame` is called with a held frame while its rows are claimed.
    """
    read_deadline = (
        deadline.reserving(_STORE_WRITE_RESERVE_S + _MIN_FETCH_BUDGET_S)
        if deadline is not None
        else None
    )
    try:
        async with asyncio.timeout(_seconds_left(read_deadline)):
            held = await _read_held(store, ref, max_frame_rows=max_frame_rows, on_frame=on_frame)
    except TimeoutError:
        logger.warning(
            "the store read for %s/%s ran out of deadline; "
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
        # just hit the identical corrupted object again.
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
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    max_frame_rows: int,
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome | None:
    """The no-op outcome of the frame the store holds under `ref` (`_read_outcome`), or
    `None` when the store does not hold `ref`. The frame is read in full under a claim on
    its rows, so a cache hit passes every check a read makes, the store's content-version
    check included, and is then discarded.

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
                f"the stored frame holds {held.num_rows:,} rows, over the "
                f"{max_frame_rows:,} this service reads"
            ),
        )
    rows = max_frame_rows if held.num_rows is None else held.num_rows
    with row_budget().claim(rows) as claim:
        frame, _trace = await claim.hold_through(held.read(max_rows=rows))
        if on_frame is not None:
            on_frame(frame)
        return _read_outcome(frame, ref=ref, attempts=0)


def _seconds_left(deadline: CallDeadline | None) -> float | None:
    """What `asyncio.timeout` takes for `deadline`: `None` for no bound, never negative."""
    return max(deadline.remaining(), 0.0) if deadline is not None else None


async def verify_parse_and_register(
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
) -> MaterialisationOutcome:
    """Verify `fetched` against `artifact_digest`, bound and parse it into a
    `Frame`, and register the result under `ref` before `write_deadline` -- or the
    outcome for whichever step failed. A `canonical` artifact is decoded in the canonical
    layout and registered only when its rows mint `ref.content_version`
    (`_put_canonical`), any other is validated cell by cell (`_parse_and_register`).

    The artifact's rows are claimed from the process's frame row budget
    (`common.service.row_budget`) once its footer gives their count, and held through the parse
    and until the store write ends; a claim that does not fit refuses
    `service_unavailable`. Before the claim, a call that asks for the party kinds
    (`kinds_asked`) refuses when the footer's columns hold a flow party role without that
    role's kind column (`data_mcp.frames.fetch.kind_columns_refusal`), so no such frame is stored
    or recorded.
    """
    refused = _digest_refusal(fetched, artifact_digest=artifact_digest, ref=ref)
    if refused is not None:
        return refused
    claim = _claimed_rows(fetched, ref=ref, settings=settings, kinds_asked=kinds_asked)
    if isinstance(claim, MaterialisationOutcome):
        return claim
    with claim:
        if canonical:
            return await _put_canonical(
                fetched,
                ref=ref,
                verify=_mints_content_version(ref),
                trace=lambda _rows_sha256: _mint_trace(
                    manifest, options=options, stamp=stamp, ref=ref, rendered_content_version=None
                ),
                writer=writer,
                store=store,
                claim=claim,
                write_deadline=write_deadline,
            )
        return await _parse_and_register(
            fetched=fetched,
            record_rendered=settings.frame_store_verify_content_version,
            ref=ref,
            manifest=manifest,
            options=options,
            stamp=stamp,
            writer=writer,
            store=store,
            claim=claim,
            write_deadline=write_deadline,
        )


def _digest_refusal(
    fetched: bytes, *, artifact_digest: str, ref: FrameRef
) -> MaterialisationOutcome | None:
    """The refusal of `fetched` when it does not hash to `artifact_digest`, else `None`."""
    computed_digest = f"sha256:{hashlib.sha256(fetched).hexdigest()}"
    if computed_digest == artifact_digest:
        return None
    logger.warning(
        "fetched bytes for %s/%s do not hash to the "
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


def _claimed_rows(
    fetched: bytes, *, ref: FrameRef, settings: Settings, kinds_asked: bool
) -> RowClaim | MaterialisationOutcome:
    """A claim on the rows `fetched` holds, read off its Parquet footer, or the refusal of
    a file that does not parse, holds more than `settings.max_frame_rows`, lacks a party
    kind column a `kinds_asked` call needs, or does not fit the row budget."""
    try:
        row_count, columns = parquet_footer(fetched)
    except pa.ArrowException as exc:
        return _unparseable(exc)
    if row_count > settings.max_frame_rows:
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.over_ceiling(
                detail=f"the data holds {row_count:,} rows, over the "
                f"{settings.max_frame_rows:,} this service reads"
            ),
        )
    if kinds_asked and (
        refusal := kind_columns_refusal(columns, frame=f"the frame apis served for {ref.spec_id}")
    ):
        return MaterialisationOutcome(status="refused", attempts=1, refusal=refusal)
    try:
        return row_budget().claim(row_count)
    except RowBudgetExhausted as exc:
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.row_budget_full(
                requested=exc.requested, free=exc.free, max_rows=exc.max_rows
            ),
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


def _mint_trace(
    manifest: Manifest,
    *,
    options: Mapping[str, Any],
    stamp: str | None,
    ref: FrameRef,
    rendered_content_version: str | None,
) -> MaterialisationTrace:
    """The trace a v1 mint's frame is stored with. It keeps the mint's `options`,
    `stamp`, the digest `ref` is named by (`_named_digest`) and the manifest's
    `content_version`, which together name `ref` (`frame_ref_for_options`)."""
    return MaterialisationTrace(
        upstream_trace=manifest.trace,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options=dict(options),
        enrichment_stamp=stamp,
        artifact_digest=_named_digest(manifest, options=options, ref=ref),
        dataset_content_version=manifest.content_version,
        rendered_content_version=rendered_content_version,
    )


async def _put_canonical(
    fetched: bytes,
    *,
    ref: FrameRef,
    verify: Callable[[str], ToolRefusal | None],
    trace: Callable[[str], MaterialisationTrace],
    writer: str,
    store: MaterialisationStore,
    claim: RowClaim,
    write_deadline: CallDeadline | None,
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome:
    """Decode `fetched` as a canonical frame, hash its rows, and store it under `ref` with
    `trace(hash)` once `verify(hash)` answers no refusal (`register_canonical`).

    The trusting decoder (`frame_from_verified_parquet_bytes`) refuses any other schema
    and checks no row order, so a frame's rows out of order or twice over refuse here when
    its hash streams them (`row_key_not_increasing`). A `pyarrow.ArrowException` or a
    `KeyError` for a missing column refuses as a `FrameError` does.
    """
    try:
        frame = frame_from_verified_parquet_bytes(fetched)
        rows_sha256 = frame_sha256(frame)
    except (FrameError, pa.ArrowException, KeyError) as exc:
        return _unparseable(exc)
    refusal = verify(rows_sha256)
    if refusal is not None:
        return MaterialisationOutcome(status="refused", attempts=1, refusal=refusal)
    return await _put(
        frame,
        ref=ref,
        trace=trace(rows_sha256),
        writer=writer,
        store=store,
        claim=claim,
        write_deadline=write_deadline,
        on_frame=on_frame,
    )


async def _parse_and_register(
    *,
    fetched: bytes,
    record_rendered: bool,
    ref: FrameRef,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    writer: str,
    store: MaterialisationStore,
    claim: RowClaim,
    write_deadline: CallDeadline | None,
) -> MaterialisationOutcome:
    """Parse the rendering `fetched` into a `Frame`, validated cell by cell
    (`frame_from_parquet_bytes`), and register it under its derived pair `ref`, unchecked,
    before `write_deadline`, or the outcome for whichever step failed. `claim` holds the
    frame's rows until the store write ends, even when it outlives `write_deadline`.

    With `record_rendered`, set while the frame store checks content versions on read, the
    trace also keeps the frame's own `content_version`, the one value its rows can be
    checked against, since its pair hashes none of them.
    """
    try:
        frame = frame_from_parquet_bytes(fetched)
        minted = mint_content_version(frame_sha256=frame_sha256(frame)) if record_rendered else None
    except (FrameError, pa.ArrowException, KeyError) as exc:
        return _unparseable(exc)
    return await _put(
        frame,
        ref=ref,
        trace=_mint_trace(
            manifest, options=options, stamp=stamp, ref=ref, rendered_content_version=minted
        ),
        writer=writer,
        store=store,
        claim=claim,
        write_deadline=write_deadline,
    )


async def _put(
    frame: Frame,
    *,
    ref: FrameRef,
    trace: MaterialisationTrace,
    writer: str,
    store: MaterialisationStore,
    claim: RowClaim,
    write_deadline: CallDeadline | None,
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome:
    """Store `frame` under `ref` before `write_deadline`, and the outcome of the write.
    `on_frame` is called with the frame once the write ends or runs out."""
    try:
        async with asyncio.timeout(_seconds_left(write_deadline)):
            await claim.hold_through(store.put(ref, frame=frame, trace=trace, writer=writer))
    except TimeoutError:
        # The store is insert-only and content-addressed, so a write the worker
        # thread lands later is the same object a retry would write. The row claim
        # stays held until that thread's write ends.
        logger.warning(
            "the store write for %s/%s ran out of deadline unconfirmed",
            ref.spec_id,
            ref.content_version,
        )
        degraded_reason: DegradedReason | None = "store_write"
    except FrameTooLarge as exc:
        # `_claimed_rows` bounds against this service's own `settings.max_frame_rows`;
        # the store's own `_max_frame_rows` is a second, independently-owned constant
        # (see `common.materialisation.stores.gcs`'s own module docstring for why the two
        # are never coupled), so a frame that passed that check can still be refused here
        # if that constant is ever set lower. No object landed, so there is nothing to
        # register -- a refusal, not a raise.
        return MaterialisationOutcome(
            status="refused",
            attempts=1,
            refusal=ToolRefusal.over_ceiling(detail=exc.reason, ceiling_kind="rows"),
        )
    else:
        degraded_reason = None
    if on_frame is not None:
        on_frame(frame)
    return _read_outcome(frame, ref=ref, attempts=1, degraded_reason=degraded_reason)


def _read_outcome(
    frame: Frame,
    *,
    ref: FrameRef,
    attempts: int,
    degraded_reason: DegradedReason | None = None,
) -> MaterialisationOutcome:
    """The outcome of a call that read or parsed `frame`, registered unless
    `degraded_reason` says otherwise, carrying what the frame itself shows. Every
    caller holds the claim on `frame`'s rows while this runs."""
    role_keys, stat_var_count = observed_shape(frame)
    return MaterialisationOutcome(
        status="registered" if degraded_reason is None else "degraded",
        attempts=attempts,
        degraded_reason=degraded_reason,
        role_keys=role_keys,
        stat_var_count=stat_var_count,
        family_summed=holds_family_ref(frame, spec_id=ref.spec_id),
    )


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
    """The artifact whose `rendering` equals the mint request's `options` with their
    `columns` sorted (`canonical_columns`), else the one whose `rendering` equals `options`
    as sent, else the first whose `rendering` equals them under their normal form
    (`_normal_rendering`), else its incomplete twin (`is_incomplete_rendering`) whose
    `complete_rendering` does, or `None`.

    apis stores each artifact's `rendering` as the request's options with unset
    fields left out, `columns` and `groupby.by` in the order sent (dfo-apis
    `render.artifact_rendering`), and a manifest lists every rendering stored under its
    pair: other callers' groupby sums and column selections sit beside the requested
    one, in no set order. Two orders of one `columns` or one `by` hold the same cells
    and rows, and `frame_ref_for` names both by one pair, so they are matched as one
    rendering. A version can hold a file for each order of one `columns`, and dfo-apis
    reads a root's file under its `columns` sorted (`root_options.mint_options`) and
    refuses a root pinned to another file. So the sorted file is taken whatever order
    the request sent, and the digest a frame's mint record pins is the file its root
    reads. A root that states a `groupby` is read with no pin check, so a `by` sent in
    another order reads the file rendered for that order where one is listed. A
    manifest whose own artifact has expired lists none that matches.

    apis links a file whose graph metadata read failed under its incomplete rendering,
    and lists it alone when no complete file of that rendering is linked. That file is
    read under its own digest (`frame_ref_for`), so its frame stays apart from a
    complete one, and `get_data` warns that its labels or types are incomplete.
    """
    sorted_columns = canonical_columns(options)
    wanted = _normal_rendering(options)
    return (
        next((a for a in manifest.artifacts if a.rendering == sorted_columns), None)
        or next((a for a in manifest.artifacts if a.rendering == options), None)
        or next(
            (a for a in manifest.artifacts if _normal_rendering(a.rendering) == wanted),
            None,
        )
        or next(
            (
                a
                for a in manifest.artifacts
                if is_incomplete_rendering(a.rendering)
                and _normal_rendering(complete_rendering(a.rendering)) == wanted
            ),
            None,
        )
    )


def canonical_columns(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` with a frame layout's `columns` sorted and each listed once, as dfo-apis
    reads a root's file (`root_options.mint_options`) and `root_rendering` states it.
    A pivot, which apis refuses beside the frame layout, writes its columns in the order
    listed, so another layout's `columns` are kept as written, as are `columns` that
    are no list of names."""
    columns = rendering.get("columns")
    if (
        rendering.get("layout") != "frame"
        or not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
    ):
        return dict(rendering)
    return {**rendering, "columns": sorted(set(columns))}


def _normal_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` with its `columns` sorted (`canonical_columns`) and `groupby.by` sorted
    (`normal_groupby`), so two orders of one `columns` or one `by` compare equal. A
    `groupby` whose `by` is no list of names is kept as written."""
    normal = canonical_columns(rendering)
    groupby = normal.get("groupby")
    if isinstance(groupby, Mapping):
        with contextlib.suppress(ValueError):
            normal["groupby"] = normal_groupby(groupby)
    return normal


def is_incomplete_rendering(rendering: Mapping[str, Any]) -> bool:
    """Whether apis linked the file of `rendering` after a failed graph metadata read
    (apis' `render.incomplete_rendering`): `rendering` carries `metadata: "incomplete"`."""
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def complete_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` without its `metadata` member: the rendering a request for its file
    sends (apis' `render.complete_rendering`)."""
    return {key: value for key, value in rendering.items() if key != METADATA_KEY}
