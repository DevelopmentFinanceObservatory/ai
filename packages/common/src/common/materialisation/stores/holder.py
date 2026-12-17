"""The process-wide materialisation store shared by every analysis-mcp and data-mcp
tool, built on `common.service.holder.Holder`. `frame_mint_record` reads a frame's mint
record from it, or from dfo-apis when the store holds none, once neither names its pair
a `/v2` dataset version; `stored_mint_record` reads the store alone; `stored_version`
reads the `/v2` dataset version a frame was read from off the trace the store keeps with
it, and `stored_dataset` the dataset pair any frame was read from. Closing the store
(`aclose_store`, logged at INFO) clears the holder, so the next `get_store()` builds an
empty in-memory store."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import ValidationError

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NamedRecord,
    NameUnread,
    named_record,
    served_version,
)
from common.materialisation.store import (
    PERMANENT_STORE_ERRORS,
    FrameExpired,
    FrameIntegrityError,
    MaterialisationStore,
)
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import (
    TRACE_FORMAT_VERSION,
    MaterialisationTrace,
    StoredFrameTrace,
)
from common.service.holder import Holder

logger = logging.getLogger(__name__)

_holder: Holder[MaterialisationStore] = Holder(default_factory=InMemoryMaterialisationStore)


def get_store() -> MaterialisationStore:
    """The process-wide store, built lazily as an unseeded default."""
    return _holder.get()


def set_store(store: MaterialisationStore | None) -> None:
    """Set or clear the store every caller resolves through."""
    _holder.set(store)


def store_is_set() -> bool:
    """Whether a store is installed, without building the default `get_store()` would;
    `factory.install_store_if_unset` needs to tell nothing-installed from a lazy default."""
    return _holder.is_set()


async def aclose_store() -> None:
    """Close the store if one was set or built, logging its type at INFO. The next
    `get_store()` builds an empty one."""
    if not _holder.is_set():
        return
    logger.info(
        "closing the materialisation store (%s); the next read builds an empty one",
        type(_holder.get()).__name__,
    )
    await _holder.aclose()


@dataclass(frozen=True, kw_only=True)
class StoreUnread:
    """The store failed a read of the frame's mint record, which a retry may mend."""


@dataclass(frozen=True, kw_only=True)
class RecordUndecodable:
    """The store holds a mint record of the frame that does not decode, which reads the
    same on every retry. `reason` is the store's (`FrameIntegrityError.reason`)."""

    reason: str


async def frame_mint_record(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> NamedRecord | StoreUnread | RecordUndecodable:
    """The mint record of the frame `{spec_id, content_version}`, read after asking
    whether its pair is a `/v2` dataset version, which has no mint record and no version
    1 route reads:

    - `FrameNotNamed` with its `version` for a pair that stands for a `/v2` version
      (`version_of`): a frame whose current-format trace marks it one, or a pair dfo-apis
      serves as one where the store holds no frame of it, or a legacy-format trace and no
      record. It is asked before any stored record, so a record written under a `/v2`
      pair never sends it to a version 1 reader. A legacy-format frame's stored record
      decides first, with no dfo-apis call;
    - the `MintRecord` the store keeps, or the one dfo-apis names
      (`record_lookup.named_record`);
    - `FrameNotNamed` for an `ops_` pair, a value that is no storable pair, and a pair
      neither names;
    - `NameOutsideContract` for a dfo-apis answer outside the route's contract or a
      fault in the lookup's code;
    - `FrameGone` and `FrameRevoked` for a file or dataset version dfo-apis no longer
      serves, `NameUnread` for a read a retry may mend, the version read's included;
    - `StoreUnread` for a failed store read, logged on the caller's `logger`;
    - `RecordUndecodable` for a stored record that does not decode (dfo-apis' renderings
      route is not asked).

    `record_verdict.verdict_of` says what each reader does with each outcome. Only a
    `spec_` pair reads the store, so any other pair builds no default store.
    """
    ref = _storable(spec_id, content_version)
    if ref is None:
        return FrameNotNamed()
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    if isinstance(trace, StoreUnread):
        return trace
    stored = None
    if _legacy(trace):
        # No shipped code wrote a record for a `/v2` frame, so a legacy frame's record
        # is a v1 mint's and decides.
        stored = await stored_mint_record(spec_id, content_version, logger=logger)
        if stored is not None:
            return stored
    version = await _version_of_trace(trace, ref, logger=logger)
    if isinstance(version, NameUnread):
        return version
    if version is not None:
        return FrameNotNamed(version=version)
    if not _legacy(trace):
        stored = await stored_mint_record(spec_id, content_version, logger=logger)
    return stored if stored is not None else await named_record(ref, logger=logger)


async def version_of(
    ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | StoreUnread | NameUnread | None:
    """The `/v2` dataset version the `spec_` pair `ref` stands for, or `None` for a pair
    that is none.

    A frame the store holds under a current-format trace
    (`MaterialisationTrace.format_version`) is answered by its `v2_version` mark alone,
    with no dfo-apis call. A legacy-format trace cannot say, and a pair the store holds
    no frame of has none, so those ask dfo-apis' version route
    (`record_lookup.served_version`). `StoreUnread` or `NameUnread` for a read a retry
    may mend, logged on `logger`."""
    trace = await _stored_trace(ref.spec_id, ref.content_version, logger=logger)
    if isinstance(trace, StoreUnread):
        return trace
    return await _version_of_trace(trace, ref, logger=logger)


async def _version_of_trace(
    trace: StoredFrameTrace | None, ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | NameUnread | None:
    """`version_of` for the frame the store holds under `trace`, `None` where none."""
    if isinstance(trace, MaterialisationTrace) and not _legacy(trace):
        return _dataset_pair(trace, spec_id=ref.spec_id) if trace.v2_version else None
    return await served_version(ref, logger=logger)


def _storable(spec_id: str, content_version: str) -> FrameRef | None:
    """The `spec_` pair `{spec_id, content_version}`, or `None` for no storable pair."""
    if not spec_id.startswith("spec_"):
        return None
    try:
        return FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return None


def _legacy(trace: StoredFrameTrace | None) -> bool:
    """Whether `trace` is a frame's legacy-format trace, which cannot say whether the
    frame was read from a `/v2` version."""
    return isinstance(trace, MaterialisationTrace) and trace.format_version < TRACE_FORMAT_VERSION


async def stored_mint_record(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> MintRecord | FrameNotNamed | StoreUnread | RecordUndecodable | None:
    """`frame_mint_record`'s outcome for the frame `{spec_id, content_version}` from the
    process's store alone: `None` where the store holds no record of a storable `spec_`
    pair, which `frame_mint_record` then asks dfo-apis to name."""
    if not spec_id.startswith("spec_"):
        return FrameNotNamed()
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return FrameNotNamed()
    try:
        return await get_store().get_mint_record(ref)
    except FrameIntegrityError as exc:
        logger.warning("mint record of %s/%s undecodable: %s", spec_id, content_version, exc.reason)
        return RecordUndecodable(reason=exc.reason)
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning("mint record of %s/%s unreadable", spec_id, content_version, exc_info=True)
        return StoreUnread()


async def stored_version(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> FrameRef | StoreUnread | None:
    """The `/v2` dataset version pair the store's frame `{spec_id, content_version}` was
    read from, for a frame whose trace marks it read from one
    (`MaterialisationTrace.v2_version`): the frame's own pair for a version's canonical
    frame, the version's for a rendering of it, such as one read with `place_types`.

    `get_data` registers a frame read from a `/v2` version with no mint record
    (`data_mcp.get_data.version_path`), so a reader that finds no record of a `spec_`
    pair asks this to tell a `/v2` frame from a pair the store does not hold. A v1
    mint's frame names its dataset pair too, without the mark, and reads `None`.
    `None` also for a pair that is no storable `spec_` pair, a frame the store does not
    hold, and one whose stored object fails the store's integrity, size or age checks;
    `StoreUnread`, logged on the caller's `logger`, for a failed read, which a retry may
    mend.
    """
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    if not isinstance(trace, MaterialisationTrace) or not trace.v2_version:
        return trace if isinstance(trace, StoreUnread) else None
    return _dataset_pair(trace, spec_id=spec_id)


async def stored_dataset(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> FrameRef | StoreUnread | None:
    """The dataset pair the store's frame `{spec_id, content_version}` was read from, as
    its trace names it (`MaterialisationTrace.dataset_content_version`), whether a `/v2`
    version or a v1 mint's dataset: the frame's own pair for a canonical frame, the
    dataset's for a rendering of it. `None` and `StoreUnread` as `stored_version`
    answers them, and `None` for a trace naming no dataset pair."""
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    if not isinstance(trace, MaterialisationTrace):
        return trace if isinstance(trace, StoreUnread) else None
    return _dataset_pair(trace, spec_id=spec_id)


def _dataset_pair(trace: MaterialisationTrace, *, spec_id: str) -> FrameRef | None:
    if trace.dataset_content_version is None:
        return None
    return FrameRef(spec_id=spec_id, content_version=trace.dataset_content_version)


async def _stored_trace(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> StoredFrameTrace | StoreUnread | None:
    """The trace the store keeps with the frame `{spec_id, content_version}`, as
    `stored_version` reads it."""
    if not spec_id.startswith("spec_"):
        return None
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return None
    try:
        return await get_store().get_trace(ref)
    except (*PERMANENT_STORE_ERRORS, FrameExpired):
        return None
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning("frame %s/%s unreadable", spec_id, content_version, exc_info=True)
        return StoreUnread()
