"""The process-wide materialisation store shared by every analysis-mcp and data-mcp
tool, built on `common.service.holder.Holder`. `frame_mint_record` reads a frame's mint
record from it, or from dfo-apis when the store holds none and its pair is no `/v2`
dataset version; `stored_mint_record` reads the store alone; `stored_version`
reads the `/v2` dataset version a frame was read from off the trace the store keeps with
it, `stored_dataset` the dataset pair any frame was read from, and `stored_derivation` what
a derived dataset's version states of how it was made. Closing the store
(`aclose_store`, logged at INFO) clears the holder, so the next `get_store()` builds an
empty in-memory store."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NamedRecord,
    NameUnread,
    VersionUnverified,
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
from common.service.settings import readers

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
    exact_reference_needed: bool = False


async def frame_mint_record(
    spec_id: str, content_version: str, *, logger: logging.Logger, v2_enabled: bool = False
) -> NamedRecord | StoreUnread | RecordUndecodable:
    """The mint record of the frame `{spec_id, content_version}`, or what says it has
    none.

    Every stored mint record names a v1 dataset pair: no shipped code wrote one for a
    `/v2` frame, and every record is written through `rendering.write_mint_record`,
    which asks `version_of` of the record's dataset pair and writes none for a `/v2`
    version or a pair it cannot read, so a stored record decides first, whether or not the store holds the frame, with no dfo-apis call.
    Without one, the version lookup identifies any `/v2` version the pair names.
    Under v2, an old frame can be certified by the exact reference route. With the
    rollout off, a miss can reach the original renderings route:

    - the `MintRecord` the store keeps, or the one dfo-apis names
      (`records.legacy.named_record`);
    - `FrameNotNamed` with its `version` for a pair with no record that stands for a
      `/v2` version (`version_of`);
    - `FrameNotNamed` for an `ops_` pair, a value that is no storable pair, and a pair
      neither names;
    - `NameOutsideContract` for a dfo-apis answer outside the route's contract or a
      fault in the lookup's code;
    - `FrameGone` and `FrameRevoked` for a file or dataset version dfo-apis no longer
      serves, `NameUnread` for a read a retry may mend, the version read's included;
    - `StoreUnread` for a failed store read, logged on the caller's `logger`;
    - `RecordUndecodable` for a stored record that does not decode (dfo-apis is not asked).

    `record_verdict.verdict_of` says what each reader does with each outcome. Only a
    `spec_` pair reads the store, so any other pair builds no default store.
    """
    v2_enabled = readers().native or v2_enabled
    stored = await stored_mint_record(spec_id, content_version, logger=logger)
    if stored is not None:
        return stored
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    version = await _frame_version(ref, logger=logger, v2_enabled=v2_enabled)
    if isinstance(version, VersionUnverified):
        return RecordUndecodable(
            reason="version_unverified", exact_reference_needed=version.exact_reference_needed
        )
    if isinstance(version, StoreUnread | NameUnread):
        return version
    if isinstance(version, FrameRef):
        return FrameNotNamed(version=version)
    if not v2_enabled:
        from common.materialisation.records.legacy.named_record import named_record  # noqa: PLC0415 -- load the rollback reader on its own path

        named = await named_record(ref, logger=logger)
        if isinstance(version, FrameNotNamed) and isinstance(named, FrameNotNamed):
            named = version
        return named
    return version if isinstance(version, FrameNotNamed) else FrameNotNamed()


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
    version = await _frame_version(ref, logger=logger, v2_enabled=False)
    return None if isinstance(version, FrameNotNamed | VersionUnverified) else version


async def _frame_version(
    ref: FrameRef, *, logger: logging.Logger, v2_enabled: bool
) -> FrameRef | FrameNotNamed | StoreUnread | NameUnread | VersionUnverified | None:
    trace = await _stored_trace(ref.spec_id, ref.content_version, logger=logger)
    if isinstance(trace, StoreUnread):
        return trace
    if isinstance(trace, MaterialisationTrace) and trace.format_version >= TRACE_FORMAT_VERSION:
        if v2_enabled and (trace.spec_id, trace.content_version) != (
            ref.spec_id,
            ref.content_version,
        ):
            logger.error(
                "Stored trace names a different frame from %s/%s", ref.spec_id, ref.content_version
            )
            return VersionUnverified()
        if trace.v2_version:
            pair = _dataset_pair(trace, spec_id=ref.spec_id)
            return VersionUnverified() if pair is None and v2_enabled else pair
        return FrameNotNamed(legacy=True)
    return await served_version(ref, logger=logger, v2_enabled=v2_enabled)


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


async def stored_derivation(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> Mapping[str, Any]:
    """What the version of a derived `/v2` dataset states of how it was made, from the trace
    the store keeps with its frame (`MaterialisationTrace.derivation`). Empty for any other
    frame, and for one whose trace the store does not hold or could not be read."""
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    return (trace.derivation if isinstance(trace, MaterialisationTrace) else None) or {}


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
