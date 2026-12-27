"""What every reader of a `spec_` frame's mint record does with what it read.

A reader of a frame `get_data` returned reads its record from the process's store, or,
when the store holds none, as dfo-apis names it (`holder.frame_mint_record`). That read
ends in one of the outcomes below, and `verdict_of` maps each to one reader-neutral
`Verdict`, so every reader answers one outcome the same way. Each reader turns a verdict
into its own refusal in one place and branches on no outcome type.

| Outcome | Verdict |
| --- | --- |
| a `MintRecord` every option of which a root is read with | `READ` |
| a `MintRecord` holding an option no root is read with | `UNKNOWN_RENDERING` |
| `FrameNotNamed`: neither the store nor dfo-apis names the frame | `SEND_AS_GIVEN` |
| `FrameNotNamed` with a `version`: a `/v2` dataset version's frame | `SEND_AS_GIVEN`, its `version` |
| `NameOutsideContract`: dfo-apis answered outside the route's contract | `SEND_AS_GIVEN` |
| `RecordUndecodable`: the stored record does not decode | `UNDECODABLE` |
| `StoreUnread`: the store failed the read | `RETRY`, service `frame-store` |
| `NameUnread`: dfo-apis could not be read | `RETRY`, service `dfo-apis` |
| `FrameGone`: the file the frame was read from aged out or was replaced | `GONE` |
| `FrameRevoked`: the dataset version it was read from is taken down | `REVOKED` |

`READ` and `UNKNOWN_RENDERING` carry the record, whose `dataset` is the pair dfo-apis
holds. `SEND_AS_GIVEN` leaves the pair to dfo-apis, which refuses a frame it does not
hold, and states no rendering. `RETRY` may be mended by the same call later. `GONE` is
mended by fetching the same data again with `get_data`, and `REVOKED` by fetching it at
a version still served.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, get_args

from common.apis.frame_reference import saved_references_for_call
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import (
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NameOutsideContract,
    NameUnread,
)
from common.materialisation.rendering import FrameRendering, unread_options
from common.materialisation.stores.holder import (
    RecordUndecodable,
    StoreUnread,
    frame_mint_record,
)
from common.service.lifecycle import LIFECYCLE
from common.service.settings import readers

# The verdict of each frame pair read in the call running now, `None` outside one
# (`lookups_for_call`). Work several requests join starts with none
# (`common.service.caller.shared_work_context`), since the call that started it
# cancels its reads when it ends.
call_verdicts: ContextVar[dict[tuple[str, str, bool], asyncio.Task[Any]] | None] = ContextVar(
    "record_verdicts_for_call", default=None
)


class Verdict(StrEnum):
    """What a reader does with a frame's record. See the module docstring."""

    READ = "read"
    UNKNOWN_RENDERING = "unknown_rendering"
    SEND_AS_GIVEN = "send_as_given"
    UNDECODABLE = "undecodable"
    RETRY = "retry"
    GONE = "gone"
    REVOKED = "revoked"


# Every outcome a read of a frame's record ends in (`holder.frame_mint_record`).
type RecordOutcome = (
    MintRecord
    | FrameNotNamed
    | NameOutsideContract
    | RecordUndecodable
    | StoreUnread
    | NameUnread
    | FrameGone
    | FrameRevoked
)


@dataclass(frozen=True, kw_only=True)
class RecordVerdict:
    """A `Verdict` with what its reader needs: the `record` of `READ` and
    `UNKNOWN_RENDERING`, the `options` no root is read with of `UNKNOWN_RENDERING`, the
    failed `service` of `RETRY` and the `reason` of `UNDECODABLE`."""

    verdict: Verdict
    record: MintRecord | None = None
    options: tuple[str, ...] = ()
    service: Literal["frame-store", "dfo-apis"] | None = None
    reason: str | None = None
    # The `/v2` dataset version a `SEND_AS_GIVEN` pair stands for (`FrameNotNamed.version`):
    # no version 1 route reads it.
    version: FrameRef | None = None
    # A trace identifies a version 1 rendering even if its mint record was lost.
    legacy: bool = False
    exact_reference_needed: bool = False

    @property
    def needs_saved_reference(self) -> bool:
        """Whether the exact internal route can certify this pair."""
        return self.exact_reference_needed or (
            self.version is None
            and (self.record is not None or self.legacy)
            and self.verdict in {Verdict.READ, Verdict.UNKNOWN_RENDERING, Verdict.SEND_AS_GIVEN}
        )

    @property
    def stated(self) -> FrameRendering | None:
        """How a root of the frame is read, for `READ`; `None` otherwise."""
        if self.verdict is Verdict.READ and self.record is not None:
            return FrameRendering(record=self.record)
        return None

    @property
    def held(self) -> tuple[str, str] | None:
        """The pair dfo-apis holds the frame's rows under, when a record names it."""
        if self.record is None:
            return None
        return self.record.dataset.spec_id, self.record.dataset.content_version


# The verdict of each outcome that holds no record.
_VERDICTS: dict[type, RecordVerdict] = {
    FrameNotNamed: RecordVerdict(verdict=Verdict.SEND_AS_GIVEN),
    # A misconfigured or older dfo-apis: the pair goes on as given and dfo-apis answers it.
    NameOutsideContract: RecordVerdict(verdict=Verdict.SEND_AS_GIVEN),
    StoreUnread: RecordVerdict(verdict=Verdict.RETRY, service="frame-store"),
    NameUnread: RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis"),
    FrameGone: RecordVerdict(verdict=Verdict.GONE),
    FrameRevoked: RecordVerdict(verdict=Verdict.REVOKED),
}
if set(_VERDICTS) | {MintRecord, RecordUndecodable} != set(get_args(RecordOutcome.__value__)):
    # A plain `raise`, kept under `python -O`: a new outcome needs its verdict here.
    raise AssertionError("every record outcome needs exactly one verdict")


def verdict_of(outcome: RecordOutcome) -> RecordVerdict:
    """The verdict of `outcome`. See the module docstring."""
    if isinstance(outcome, MintRecord):
        if unread := unread_options(outcome):
            return RecordVerdict(
                verdict=Verdict.UNKNOWN_RENDERING, record=outcome, options=tuple(unread)
            )
        return RecordVerdict(verdict=Verdict.READ, record=outcome)
    if isinstance(outcome, RecordUndecodable):
        return RecordVerdict(
            verdict=Verdict.UNDECODABLE,
            reason=outcome.reason,
            exact_reference_needed=outcome.exact_reference_needed,
        )
    if isinstance(outcome, FrameNotNamed):
        return RecordVerdict(
            verdict=Verdict.SEND_AS_GIVEN, version=outcome.version, legacy=outcome.legacy
        )
    return _VERDICTS[type(outcome)]


@contextmanager
def lookups_for_call() -> Generator[None]:
    """Keep the verdict of each pair and rollout mode for the enclosing call. Readers
    using the same mode, including a rebuild or in-process child call, share the read
    even if a record write happens meanwhile. Inside an enclosing call it keeps that
    call's verdicts. On leaving the outermost, a read still running, which only a reader
    that stopped waiting leaves, is cancelled and handed to the process lifecycle
    (`common.service.lifecycle.LIFECYCLE`). A read handed over before the shutdown's
    drain ends is waited for, up to its deadline, before the store and the dfo-apis
    client it reads through close; one handed over after the drain ended, as a call
    still unwinding then hands it, is cancelled at once and logged (`Lifecycle.keep`)."""
    if call_verdicts.get() is not None:
        yield
        return
    held: dict[tuple[str, str, bool], asyncio.Task[RecordVerdict]] = {}
    token = call_verdicts.set(held)
    try:
        with saved_references_for_call():
            yield
    finally:
        call_verdicts.reset(token)
        for read in held.values():
            read.cancel()
            LIFECYCLE.keep(read)


async def frame_verdict(
    spec_id: str, content_version: str, *, logger: logging.Logger, v2_enabled: bool = False
) -> RecordVerdict:
    """The verdict of reading the record of the frame `{spec_id, content_version}`
    (`holder.frame_mint_record`), or the one read earlier in the call
    (`lookups_for_call`). A failed read is logged on `logger`, the first reader's own."""
    v2_enabled = readers().native or v2_enabled
    held = call_verdicts.get()
    if held is None:
        return verdict_of(
            await frame_mint_record(spec_id, content_version, logger=logger, v2_enabled=v2_enabled)
        )
    pair = (spec_id, content_version, v2_enabled)
    read = held.get(pair)
    if read is None:

        async def first() -> RecordVerdict:
            return verdict_of(
                await frame_mint_record(
                    spec_id, content_version, logger=logger, v2_enabled=v2_enabled
                )
            )

        read = held[pair] = asyncio.ensure_future(first())
    # A reader that stops waiting leaves the read to the others.
    return await asyncio.shield(read)
