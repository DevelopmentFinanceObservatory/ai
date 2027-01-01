"""The materialisation interface: the store `get_data` writes frames through and analysis-mcp's
verbs read them from.

Frames are content-addressed, so a pair names the same frame whoever asks, and a read has no
ownership check. A caller claims rows from the process's row budget between `open` and
`HeldFrame.read`, so the download and the decode run under a claim. A mint record is a second object
under the frame's pair: it can be written for a frame the store already has, and it outlives an
in-memory frame's eviction.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.trace import StoredFrameTrace

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame


class FrameIntegrityError(Exception):
    """A stored object fails an integrity check. The object itself is wrong, so a retry never helps,
    unlike `FrameTooLarge`, whose bytes are exactly what `put` wrote.
    """

    def __init__(self, ref: FrameRef, *, reason: str) -> None:
        self.ref = ref
        self.reason = reason
        super().__init__(
            f"frame integrity check failed: {ref.spec_id}, {ref.content_version}: {reason}"
        )


class FrameTooLarge(Exception):  # noqa: N818 -- named for the refusal it maps to, not a generic "Error"
    """A stored object is over a ceiling of this store or the caller's claim, found before decoding.

    Nothing about it is corrupt, so a narrower `frame_ref` can succeed. The identical pair fails
    again.
    """

    def __init__(self, ref: FrameRef, *, reason: str) -> None:
        self.ref = ref
        self.reason = reason
        super().__init__(f"frame too large: {ref.spec_id}, {ref.content_version}: {reason}")


# The identical pair meets these on every read, so a caller need not read it again.
PERMANENT_STORE_ERRORS: tuple[type[Exception], ...] = (FrameIntegrityError, FrameTooLarge)


class FrameExpired(Exception):  # noqa: N818 -- named for the refusal it maps to, not a generic "Error"
    """A frame that aged out, measured from the pair's first `put` and not extended by reads.

    `get` returns `None` for a pair never registered or evicted under an entry cap. Saying that the
    pair existed is safe, since a caller that names it got it from a real tool response.
    """

    def __init__(self, ref: FrameRef) -> None:
        self.ref = ref
        super().__init__(f"frame expired: {ref.spec_id}, {ref.content_version}")


class FrameReader(Protocol):
    def __call__(self, *, max_rows: int) -> Awaitable[tuple[Frame, StoredFrameTrace]]: ...


@dataclass(frozen=True, kw_only=True)
class HeldFrame:
    """A pair a store has, found before any of its bytes are read.

    `num_rows` is `None` for an object stored without a count. `read(max_rows=...)` takes the rows
    the caller claimed. It raises `FrameTooLarge`, `FrameIntegrityError`, or `FrameExpired` for an
    object deleted since `open` found it.
    """

    num_rows: int | None
    read: FrameReader


@dataclass(frozen=True, kw_only=True)
class FrameListing:
    """`created_at` is when the object was first written, the instant its retention runs from."""

    ref: FrameRef
    created_at: datetime


class MaterialisationStore(Protocol):
    async def put(
        self, ref: FrameRef, *, frame: Frame, trace: StoredFrameTrace, writer: str
    ) -> None:
        """Idempotent: a frame already under `ref` stays as first written, and its retention runs
        from that first write. `writer` is the first writer's identity, which no read path
        returns.
        """
        ...

    async def get(self, ref: FrameRef) -> tuple[Frame, StoredFrameTrace] | None:
        """`None` for a pair never registered, or evicted under an entry cap. Raises `FrameExpired`
        for one that aged out. A read never extends retention.
        """
        ...

    async def open(self, ref: FrameRef) -> HeldFrame | None:
        """As `get`, but raises only for what the store knows before it reads the object. Every
        other check runs in `HeldFrame.read`.
        """
        ...

    async def get_trace(self, ref: FrameRef) -> StoredFrameTrace | None:
        """The trace `put` stored, without decoding a row. Answers and raises as `get`."""
        ...

    async def list_frames(self) -> list[FrameListing]:
        """Oldest first, so a frame comes before the results computed from it. Reads no frame's
        bytes.
        """
        ...

    async def put_mint_record(self, record: MintRecord) -> None:
        """First writer wins, whether or not the pair's frame is stored."""
        ...

    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        """Raises `FrameIntegrityError` for a record that does not decode or names another pair."""
        ...

    async def aclose(self) -> None: ...
