from __future__ import annotations

import functools
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.store import FrameExpired, FrameListing, FrameTooLarge, HeldFrame
from common.materialisation.trace import StoredFrameTrace

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame


# Matches the retention window of the Datasets working tier.
FRAME_TTL = timedelta(days=30)

# A long-lived process adds an entry for every `get_data` version and every verb result.
DEFAULT_MAX_ENTRIES = 256

# Well above the frame cap: a record is small, and a derived frame's recipe needs its roots' records
# after the root frames are evicted.
MAX_MINT_RECORDS = 8_192


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def _held(
    ref: FrameRef, frame: Frame, trace: StoredFrameTrace, *, max_rows: int
) -> tuple[Frame, StoredFrameTrace]:
    if frame.num_rows > max_rows:
        raise FrameTooLarge(
            ref, reason=f"frame has {frame.num_rows} rows, over this read's {max_rows}-row limit"
        )
    return frame, trace


def _listing_order(listing: FrameListing) -> tuple[datetime, str, str]:
    return listing.created_at, listing.ref.spec_id, listing.ref.content_version


@dataclass(frozen=True, kw_only=True)
class _StoredEntry:
    frame: Frame
    trace: StoredFrameTrace
    created_at: datetime


class InMemoryMaterialisationStore:
    """An in-process store, lost on restart, for local development and tests.

    `created_at` is the retention clock, fixed at the first `put`. The dict's order is recency of
    touch and only picks what to evict, so the two can diverge. Evicting or expiring a frame leaves
    its mint record.
    """

    def __init__(
        self, *, now: Callable[[], datetime] = _utcnow, max_entries: int = DEFAULT_MAX_ENTRIES
    ) -> None:
        self._now = now
        self._max_entries = max_entries
        self._entries: OrderedDict[tuple[str, str], _StoredEntry] = OrderedDict()
        self._mint_records: dict[tuple[str, str], MintRecord] = {}

    async def put(
        self, ref: FrameRef, *, frame: Frame, trace: StoredFrameTrace, writer: str
    ) -> None:
        del writer  # the in-memory store records no writer
        key = (ref.spec_id, ref.content_version)
        existing = self._entries.get(key)
        if existing is not None:
            if self._now() - existing.created_at <= FRAME_TTL:
                # An idempotent re-put keeps the entry as first written, and touches it for eviction
                # only.
                self._entries.move_to_end(key)
                return
            # An expired entry is written afresh. `ref` is content-addressed, so the bytes are
            # equivalent.
        elif len(self._entries) >= self._max_entries:
            self._drop_expired()
            if len(self._entries) >= self._max_entries:
                # Safe to evict: a caller that resolves this pair gets `frame_not_held`, whose fix
                # says to re-run the tool.
                self._entries.popitem(last=False)
        self._entries[key] = _StoredEntry(frame=frame, trace=trace, created_at=self._now())
        self._entries.move_to_end(key)

    async def get(self, ref: FrameRef) -> tuple[Frame, StoredFrameTrace] | None:
        entry = self._live_entry(ref)
        return None if entry is None else (entry.frame, entry.trace)

    async def open(self, ref: FrameRef) -> HeldFrame | None:
        """The frame is already decoded, so a caller's claim covers no new allocation here."""
        entry = self._live_entry(ref)
        if entry is None:
            return None
        return HeldFrame(
            num_rows=entry.frame.num_rows,
            read=functools.partial(_held, ref, entry.frame, entry.trace),
        )

    async def get_trace(self, ref: FrameRef) -> StoredFrameTrace | None:
        entry = self._live_entry(ref)
        return None if entry is None else entry.trace

    async def list_frames(self) -> list[FrameListing]:
        """Touches no entry's eviction recency."""
        now = self._now()
        listings = [
            FrameListing(
                ref=FrameRef(spec_id=spec_id, content_version=content_version),
                created_at=entry.created_at,
            )
            for (spec_id, content_version), entry in self._entries.items()
            if now - entry.created_at <= FRAME_TTL
        ]
        return sorted(listings, key=_listing_order)

    async def put_mint_record(self, record: MintRecord) -> None:
        key = (record.frame.spec_id, record.frame.content_version)
        if key in self._mint_records:
            return
        if len(self._mint_records) >= MAX_MINT_RECORDS:
            del self._mint_records[next(iter(self._mint_records))]
        self._mint_records[key] = record

    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        return self._mint_records.get((ref.spec_id, ref.content_version))

    def _live_entry(self, ref: FrameRef) -> _StoredEntry | None:
        key = (ref.spec_id, ref.content_version)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._now() - entry.created_at > FRAME_TTL:
            raise FrameExpired(ref)
        self._entries.move_to_end(key)
        return entry

    async def aclose(self) -> None:
        pass

    def _drop_expired(self) -> None:
        """A full scan, since the dict's order is by touch and not by age."""
        now = self._now()
        expired_keys = [
            key for key, entry in self._entries.items() if now - entry.created_at > FRAME_TTL
        ]
        for key in expired_keys:
            del self._entries[key]
