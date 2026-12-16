"""The process-wide materialisation store shared by every analysis-mcp and data-mcp
tool, built on `common.service.holder.Holder`. `frame_mint_record` reads a frame's mint
record from it, or from dfo-apis when the store holds none; `stored_mint_record` reads
the store alone; `stored_version` reads the `/v2` dataset version a frame was read from
off the trace the store keeps with it. Closing the store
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
from common.materialisation.trace import MaterialisationTrace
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
    """The mint record the process's store keeps for the frame `{spec_id, content_version}`,
    or what dfo-apis names for it (`record_lookup.named_record`):

    - the `MintRecord` the store keeps, or the one dfo-apis names;
    - `FrameNotNamed` for an `ops_` pair, a value that is no storable pair, and a pair
      neither names; and with its `version` for a frame the store holds as one read
      from a `/v2` dataset version (`stored_version`), or a pair the store does not hold
      that dfo-apis serves as one (`record_lookup.served_version`, asked before the
      version 1 lookup), whose record dfo-apis' version 1 route never names, so it is
      not asked;
    - `NameOutsideContract` for a dfo-apis answer outside the route's contract or a
      fault in the lookup's code;
    - `FrameGone` and `FrameRevoked` for a file or dataset version dfo-apis no longer
      serves, `NameUnread` for a read a retry may mend;
    - `StoreUnread` for a failed store read, logged on the caller's `logger`;
    - `RecordUndecodable` for a stored record that does not decode (dfo-apis is not asked).

    `record_verdict.verdict_of` says what each reader does with each outcome. Only a
    `spec_` pair reads the store, so any other pair builds no default store.
    """
    stored = await stored_mint_record(spec_id, content_version, logger=logger)
    if stored is not None:
        return stored
    version = await stored_version(spec_id, content_version, logger=logger)
    if isinstance(version, StoreUnread):
        return version
    if version is not None:
        return FrameNotNamed(version=version)
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    served = await served_version(ref, logger=logger)
    if isinstance(served, NameUnread):
        return served
    if served is not None:
        return FrameNotNamed(version=served)
    return await named_record(ref, logger=logger)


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
    read from, as the trace the store keeps with it states
    (`MaterialisationTrace.dataset_content_version`): the frame's own pair for a
    version's canonical frame, the version's for a rendering of it, such as one read
    with `place_types`.

    `get_data` registers a frame read from a `/v2` version with no mint record
    (`data_mcp.get_data.version_path`), so a reader that finds no record of a `spec_`
    pair asks this to tell a `/v2` frame from a pair the store does not hold.
    `None` for a pair that is no storable `spec_` pair, a frame the store does not hold
    or holds under a trace naming no version, and one whose stored object fails the
    store's integrity, size or age checks; `StoreUnread`, logged on the caller's
    `logger`, for a failed read, which a retry may mend.
    """
    if not spec_id.startswith("spec_"):
        return None
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return None
    try:
        trace = await get_store().get_trace(ref)
    except (*PERMANENT_STORE_ERRORS, FrameExpired):
        return None
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning("frame %s/%s unreadable", spec_id, content_version, exc_info=True)
        return StoreUnread()
    if not isinstance(trace, MaterialisationTrace) or trace.dataset_content_version is None:
        return None
    return FrameRef(spec_id=spec_id, content_version=trace.dataset_content_version)
