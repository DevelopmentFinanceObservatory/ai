"""What every reader of a `spec_` frame's mint record does with what it read.

`verdict_of` maps each outcome to one `Verdict`, so every reader answers it the same way and
branches on no outcome type. `SEND_AS_GIVEN` leaves the pair to dfo-apis, which refuses a frame it
does not have, and states no rendering. `RETRY` may be mended by the same call later.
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
    FrameNotNamed,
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

# The verdict of each pair read in the running call, `None` outside one. Work several requests join
# starts with none, since the call that started it cancels its reads when it ends.
call_verdicts: ContextVar[dict[tuple[str, str], asyncio.Task[Any]] | None] = ContextVar(
    "record_verdicts_for_call", default=None
)


class Verdict(StrEnum):
    """What a reader does with a frame's record. See the module docstring."""

    READ = "read"
    UNKNOWN_RENDERING = "unknown_rendering"
    SEND_AS_GIVEN = "send_as_given"
    UNDECODABLE = "undecodable"
    RETRY = "retry"


type RecordOutcome = (
    MintRecord | FrameNotNamed | NameOutsideContract | RecordUndecodable | StoreUnread | NameUnread
)


@dataclass(frozen=True, kw_only=True)
class RecordVerdict:
    """`options` are those no root is read with, `service` is the one that failed on `RETRY`."""

    verdict: Verdict
    record: MintRecord | None = None
    options: tuple[str, ...] = ()
    service: Literal["frame-store", "dfo-apis"] | None = None
    reason: str | None = None
    # The `/v2` dataset version the pair stands for, which no version 1 route reads.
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
        if self.verdict is Verdict.READ and self.record is not None:
            return FrameRendering(record=self.record)
        return None

    @property
    def held(self) -> tuple[str, str] | None:
        """The pair dfo-apis has the frame's rows under, when a record names it."""
        if self.record is None:
            return None
        return self.record.dataset.spec_id, self.record.dataset.content_version


_VERDICTS: dict[type, RecordVerdict] = {
    FrameNotNamed: RecordVerdict(verdict=Verdict.SEND_AS_GIVEN),
    # A misconfigured or older dfo-apis, which answers the pair itself.
    NameOutsideContract: RecordVerdict(verdict=Verdict.SEND_AS_GIVEN),
    StoreUnread: RecordVerdict(verdict=Verdict.RETRY, service="frame-store"),
    NameUnread: RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis"),
}
if set(_VERDICTS) | {MintRecord, RecordUndecodable} != set(get_args(RecordOutcome.__value__)):
    # A plain `raise`, kept under `python -O`.
    raise AssertionError("every record outcome needs exactly one verdict")


def verdict_of(outcome: RecordOutcome) -> RecordVerdict:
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
    """Keep each pair's verdict for the enclosing call, so its readers agree even if a record is
    written meanwhile.

    On leaving the outermost block, a read that still runs is cancelled and handed to `LIFECYCLE`,
    which waits for it before the store and the dfo-apis client it reads through close.
    """
    if call_verdicts.get() is not None:
        yield
        return
    held: dict[tuple[str, str], asyncio.Task[RecordVerdict]] = {}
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
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> RecordVerdict:
    """A failed read is logged on `logger`, the first reader's."""
    held = call_verdicts.get()
    if held is None:
        return verdict_of(await frame_mint_record(spec_id, content_version, logger=logger))
    pair = (spec_id, content_version)
    read = held.get(pair)
    if read is None:

        async def first() -> RecordVerdict:
            return verdict_of(await frame_mint_record(spec_id, content_version, logger=logger))

        read = held[pair] = asyncio.ensure_future(first())
    # A reader that stops waiting leaves the read to the others.
    return await asyncio.shield(read)
