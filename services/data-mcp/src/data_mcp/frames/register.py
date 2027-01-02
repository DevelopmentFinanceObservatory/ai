"""Registers a dataset version's frames in the shared materialisation store, where analysis-mcp's
verbs resolve a `frame_ref`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Literal

import pyarrow as pa
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_ref import FrameRef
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
from dfo_frame_grammar import Frame, FrameError, frame_sha256

from data_mcp.frames.fetch import (
    parquet_footer,
)
from data_mcp.frames.parse import holds_family_ref, observed_shape
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.settings import Settings

logger = logging.getLogger(__name__)

__all__ = [
    "DegradedReason",
    "LoadBytes",
    "MaterialisationOutcome",
    "register_canonical",
    "register_rendering",
]


# Left of a caller's deadline for the digest check, parse and store write after the fetch.
_STORE_WRITE_RESERVE_S = 10.0

# The store read must end with this plus `_STORE_WRITE_RESERVE_S` left, so the fetch after a read
# that runs out still gets at least this much.
_MIN_FETCH_BUDGET_S = 5.0

# Left of a caller's deadline for the rendering of its result.
_AFTER_WRITE_RESERVE_S = 3.0


# `"store_unchecked"` means the store read ran out of deadline, so the frame may be there, and the
# bytes were not fetched. `"store_write"` means the frame was parsed but the write did not finish in
# time.
DegradedReason = Literal["fetch", "store_unchecked", "store_write"]


@dataclass(frozen=True, kw_only=True)
class MaterialisationOutcome:
    """The result of one registration.

    `attempts` counts the GETs actually made, `0` when the frame was already stored. After a
    `"store_write"` degrade the worker thread may still land the write. The frame's columns and
    `family_summed` are set whenever this call read or parsed a frame.

    It has no reference to the frame itself, so the rows are freed when the row claim they were read
    under ends.
    """

    status: Literal["registered", "degraded", "refused"]
    attempts: int
    refusal: ToolRefusal | None = None
    degraded_reason: DegradedReason | None = None
    role_keys: tuple[str, ...] | None = None
    stat_var_count: int | None = None
    family_summed: bool | None = None
    frame_ref: FrameRef | None = None


# The bytes on a store miss, checked against whatever names them, or the outcome that ends the call.
# Takes the seconds the fetch may take and the reason a failed one degrades with.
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
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome:
    """Register the canonical frame of a `/v2` version under `ref`, or report why it could not.

    The store is read first, so repeated reads of one frame fetch it once. `verify` takes the
    frame's `frame_sha256` and refuses a frame that is not the one `ref` names. With
    `Settings.frame_store_verify_content_version` on, a stored frame is checked too. An exception
    `load_bytes` raises propagates.

    No mint record is written, since no version 1 route serves the pair a record would send it to.
    The trace names the version.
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
        outcome = checked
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
            on_frame=on_frame,
        )
    return outcome if outcome.status == "refused" else replace(outcome, frame_ref=ref)


async def register_rendering(
    frame: Frame,
    *,
    ref: FrameRef,
    trace: MaterialisationTrace,
    writer: str,
    deadline: CallDeadline | None,
) -> MaterialisationOutcome:
    """Store `frame`, a rendering built in memory from a registered canonical frame, under its pair
    `ref`.

    `register_canonical` cannot do this: it decodes bytes in the canonical layout, which refuses a
    rendering's added columns, and its `verify` names the canonical pair, whose rows hash differs.
    """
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
    on_frame: OnFrame | None,
) -> MaterialisationOutcome:
    budget_s = _fetch_budget(settings, ref=ref, deadline=deadline)
    if budget_s is None:
        return MaterialisationOutcome(status="degraded", attempts=0, degraded_reason=failure_reason)
    loaded = await load_bytes(budget_s, failure_reason)
    if isinstance(loaded, MaterialisationOutcome):
        return loaded
    claim = _claimed_rows(loaded, ref=ref, settings=settings)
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


def _fetch_budget(
    settings: Settings, *, ref: FrameRef, deadline: CallDeadline | None
) -> float | None:
    """`None` when too little of `deadline` is left to start a fetch."""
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
    if deadline is None:
        return None
    return deadline.reserving(_AFTER_WRITE_RESERVE_S)


async def _check_store(
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    max_frame_rows: int,
    deadline: CallDeadline | None,
    on_frame: OnFrame | None = None,
) -> MaterialisationOutcome | DegradedReason:
    """The outcome the store read settles, or the reason a failed fetch after it reports. A read
    that runs out of deadline returns `"store_unchecked"`, since the pair may be there.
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
        # Content-addressed and insert-only, so registering again would hit the identical corrupted
        # object.
        return MaterialisationOutcome(
            status="refused",
            attempts=0,
            refusal=ToolRefusal.frame_integrity_failed(
                spec_id=ref.spec_id, content_version=ref.content_version, reason=exc.reason
            ),
        )
    except FrameTooLarge as exc:
        # Registering again would hit the same object, which is over the store's ceiling or this
        # service's, so only a narrower scope gets past it.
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
    """`None` when the store does not have `ref`. The frame is read in full, so a cache hit passes
    every check a read makes, and is then discarded.

    The claim is the recorded row count, or `max_frame_rows` without one, and lasts until the read's
    worker thread ends, even when the deadline cuts it off.

    Raises:
        FrameTooLarge: The recorded count is over `max_frame_rows`.
        RowBudgetExhausted: The rows do not fit.
    """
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
    return max(deadline.remaining(), 0.0) if deadline is not None else None


def _claimed_rows(
    fetched: bytes, *, ref: FrameRef, settings: Settings
) -> RowClaim | MaterialisationOutcome:
    """Read off the Parquet footer. Refuses a file that does not parse, has more than
    `settings.max_frame_rows`, or does not fit the row budget.
    """
    try:
        row_count, _columns = parquet_footer(fetched)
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
    return MaterialisationOutcome(
        status="refused",
        attempts=1,
        refusal=ToolRefusal.upstream_response_unusable(
            detail=f"the fetched artifact did not parse into a valid frame: {exc}"
        ),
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
    """The trusting decoder refuses any other schema and checks no row order, so rows out of order
    or twice over refuse only when the hash streams them (`row_key_not_increasing`).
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
    """`on_frame` is called with the frame once the write ends or runs out."""
    try:
        async with asyncio.timeout(_seconds_left(write_deadline)):
            await claim.hold_through(store.put(ref, frame=frame, trace=trace, writer=writer))
    except TimeoutError:
        # The store is insert-only and content-addressed, so a write the worker thread lands later
        # is the same object a retry would write.
        logger.warning(
            "the store write for %s/%s ran out of deadline unconfirmed",
            ref.spec_id,
            ref.content_version,
        )
        degraded_reason: DegradedReason | None = "store_write"
    except FrameTooLarge as exc:
        # `_claimed_rows` checks this service's `settings.max_frame_rows`. The store's ceiling is a
        # separate constant, so it can still refuse here if it is set lower.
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
    """Every caller has a claim on `frame`'s rows while this runs."""
    role_keys, stat_var_count = observed_shape(frame)
    return MaterialisationOutcome(
        status="registered" if degraded_reason is None else "degraded",
        attempts=attempts,
        degraded_reason=degraded_reason,
        role_keys=role_keys,
        stat_var_count=stat_var_count,
        family_summed=holds_family_ref(frame, spec_id=ref.spec_id),
    )
