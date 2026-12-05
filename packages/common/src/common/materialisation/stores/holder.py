"""The process-wide materialisation store shared by every analysis-mcp and
data-mcp tool. Built on `common.service.holder.Holder`, giving every consumer the
same `get_store`/`set_store`/`aclose_store` module-function surface.
`frame_mint_record` reads a frame's mint record from that store, or from dfo-apis when the
store holds none (`record_lookup.named_record`). Closing the store (`aclose_store`) clears the
holder, so the next `get_store()` builds an empty in-memory store holding no frame and no
mint record; the close is logged at INFO."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import ValidationError

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NamedRecord,
    named_record,
)
from common.materialisation.store import FrameIntegrityError, MaterialisationStore
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.holder import Holder

logger = logging.getLogger(__name__)

_holder: Holder[MaterialisationStore] = Holder(default_factory=InMemoryMaterialisationStore)


def get_store() -> MaterialisationStore:
    """Return the process-wide materialisation store, building an unseeded default lazily."""
    return _holder.get()


def set_store(store: MaterialisationStore | None) -> None:
    """Set (or clear) the materialisation store every caller resolves through."""
    _holder.set(store)


def store_is_set() -> bool:
    """Whether a store is already installed, without lazily building the default one
    `get_store()` would. `factory.install_store_if_unset` is the only caller: it needs
    to tell "nothing installed yet" apart from "the lazy default already exists" before
    deciding whether to install its own."""
    return _holder.is_set()


async def aclose_store() -> None:
    """Close the materialisation store, if one was ever set or lazily built, and log the
    close at INFO with the store's type. The next `get_store()` builds an empty one."""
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
    or, when it keeps none, what dfo-apis names for it (`record_lookup.named_record`).

    It returns one of:

    - the `MintRecord` the store keeps, or the one dfo-apis names;
    - `FrameNotNamed` for an `ops_` pair, a value that is not a pair the store could
      hold, and a pair neither names;
    - `NameOutsideContract` for a dfo-apis answer outside the route's contract, or a
      fault in the lookup's own code;
    - `FrameGone` and `FrameRevoked` for a file or dataset version dfo-apis no longer
      serves, and `NameUnread` for a dfo-apis read that may pass on a retry;
    - `StoreUnread` for a store read that fails, logged on `logger`, the caller's own;
    - `RecordUndecodable` for a stored record that does not decode, which the store's
      own record holds, so dfo-apis is not asked.

    `record_verdict.verdict_of` says what each reader does with each outcome. The store
    is read only for a `spec_` pair, so a call with any other pair builds no default
    store.
    """
    if not spec_id.startswith("spec_"):
        return FrameNotNamed()
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return FrameNotNamed()
    try:
        record = await get_store().get_mint_record(ref)
    except FrameIntegrityError as exc:
        logger.warning("mint record of %s/%s undecodable: %s", spec_id, content_version, exc.reason)
        return RecordUndecodable(reason=exc.reason)
    except Exception:
        # Broad on purpose: the store's failure modes belong to its backend (the
        # storage client, its auth and its transport).
        logger.warning("mint record of %s/%s unreadable", spec_id, content_version, exc_info=True)
        return StoreUnread()
    if record is not None:
        return record
    return await named_record(ref, logger=logger)
