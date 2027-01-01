"""The process-wide materialisation store, and the reads of what it knows about a frame.

Closing the store clears the holder, so the next `get_store()` builds an empty in-memory one.
"""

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

logger = logging.getLogger(__name__)

_holder: Holder[MaterialisationStore] = Holder(default_factory=InMemoryMaterialisationStore)


def get_store() -> MaterialisationStore:
    return _holder.get()


def set_store(store: MaterialisationStore | None) -> None:
    _holder.set(store)


def store_is_set() -> bool:
    """Does not build the default that `get_store()` would."""
    return _holder.is_set()


async def aclose_store() -> None:
    if not _holder.is_set():
        return
    logger.info(
        "closing the materialisation store (%s); the next read builds an empty one",
        type(_holder.get()).__name__,
    )
    await _holder.aclose()


@dataclass(frozen=True, kw_only=True)
class StoreUnread:
    """A retry may mend it."""


@dataclass(frozen=True, kw_only=True)
class RecordUndecodable:
    """Reads the same on every retry. `reason` is the store's."""

    reason: str
    exact_reference_needed: bool = False


async def frame_mint_record(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> NamedRecord | StoreUnread | RecordUndecodable:
    """The mint record of the frame, or what says it has none.

    A stored record decides first, with no dfo-apis call: every writer goes through
    `rendering.write_mint_record`, so none names a `/v2` version. Without one, dfo-apis says whether
    the pair is a `/v2` version or a frame it names. A fault in the lookup's code is
    `NameOutsideContract`. `NameUnread` and `StoreUnread` may be mended by a retry. Only a `spec_`
    pair reads the store, so any other pair builds no default store.
    """
    stored = await stored_mint_record(spec_id, content_version, logger=logger)
    if stored is not None:
        return stored
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    version = await _frame_version(ref, logger=logger)
    if isinstance(version, VersionUnverified):
        return RecordUndecodable(
            reason="version_unverified", exact_reference_needed=version.exact_reference_needed
        )
    if isinstance(version, StoreUnread | NameUnread):
        return version
    if isinstance(version, FrameRef):
        return FrameNotNamed(version=version)
    return version if isinstance(version, FrameNotNamed) else FrameNotNamed()


async def version_of(
    ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | StoreUnread | NameUnread | VersionUnverified | None:
    """The `/v2` dataset version the `spec_` pair `ref` stands for, or `None` for a pair that is
    none.

    A current-format trace answers by its `v2_version` mark alone. A legacy trace cannot say, and a
    pair the store has no frame of has none, so those ask dfo-apis. `VersionUnverified` names no
    version and does not say there is none.
    """
    version = await _frame_version(ref, logger=logger)
    if isinstance(version, VersionUnverified):
        # The exact reference may still name the pair, but no `/v2` version is under it.
        return None if version.exact_reference_needed and not version.moved else version
    return None if isinstance(version, FrameNotNamed) else version


async def _frame_version(
    ref: FrameRef, *, logger: logging.Logger
) -> FrameRef | FrameNotNamed | StoreUnread | NameUnread | VersionUnverified | None:
    trace = await _stored_trace(ref.spec_id, ref.content_version, logger=logger)
    if isinstance(trace, StoreUnread):
        return trace
    if isinstance(trace, MaterialisationTrace) and trace.format_version >= TRACE_FORMAT_VERSION:
        if (trace.spec_id, trace.content_version) != (
            ref.spec_id,
            ref.content_version,
        ):
            logger.error(
                "Stored trace names a different frame from %s/%s", ref.spec_id, ref.content_version
            )
            return VersionUnverified()
        if trace.v2_version:
            pair = _dataset_pair(trace, spec_id=ref.spec_id)
            if pair is None:
                logger.error(
                    "Stored trace of the /v2 frame %s/%s names no dataset pair",
                    ref.spec_id,
                    ref.content_version,
                )
                return VersionUnverified()
            return pair
        return FrameNotNamed(legacy=True)
    return await served_version(ref, logger=logger)


async def stored_mint_record(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> MintRecord | FrameNotNamed | StoreUnread | RecordUndecodable | None:
    """From the store alone. `None` where it has no record of a storable `spec_` pair."""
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
    """The `/v2` version the stored frame was read from: its pair, or the version's for a rendering.

    Such a frame has no mint record, so a reader that finds none asks this. `None` for a v1 mint's
    frame, a pair that is not stored, and an object that fails the store's checks.
    """
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    if not isinstance(trace, MaterialisationTrace) or not trace.v2_version:
        return trace if isinstance(trace, StoreUnread) else None
    return _dataset_pair(trace, spec_id=spec_id)


async def stored_dataset(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> FrameRef | StoreUnread | None:
    """The dataset pair the stored frame was read from, `/v2` version or v1 mint. `None` also for a
    trace naming no dataset pair.
    """
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    if not isinstance(trace, MaterialisationTrace):
        return trace if isinstance(trace, StoreUnread) else None
    return _dataset_pair(trace, spec_id=spec_id)


async def stored_derivation(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> Mapping[str, Any]:
    """Empty for a frame of no derived `/v2` dataset, and where the trace could not be read."""
    trace = await _stored_trace(spec_id, content_version, logger=logger)
    return (trace.derivation if isinstance(trace, MaterialisationTrace) else None) or {}


def _dataset_pair(trace: MaterialisationTrace, *, spec_id: str) -> FrameRef | None:
    if trace.dataset_content_version is None:
        return None
    return FrameRef(spec_id=spec_id, content_version=trace.dataset_content_version)


async def _stored_trace(
    spec_id: str, content_version: str, *, logger: logging.Logger
) -> StoredFrameTrace | StoreUnread | None:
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
