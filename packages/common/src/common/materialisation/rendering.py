"""The rendering a `spec_` frame has, as its mint record states it.

A frame recovered at its Spec's newest version, or exported, must have the rows the caller's frame
has, and those depend on the rendering: a `groupby` sums them and `without_party_totals` cuts them.
Where neither the store nor dfo-apis names a pair, nobody can state its rendering.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import (
    DEFAULT_MINT_OPTIONS,
    MintRecord,
    normal_groupby,
)
from common.materialisation.records.record_lookup import NameUnread, VersionUnverified
from common.materialisation.stores.holder import StoreUnread, get_store, version_of

# The mint options dfo-apis reads a root with (`analysis_roots.dataset_root`).
ROOT_READ_OPTIONS = frozenset(
    {"format", "bundle", "layout", "columns", "without_party_totals", "groupby"}
)


# How long a reply waits on the store for a best-effort record write.
RECORD_WRITE_TIMEOUT_S = 2.0


def root_rendering(record: MintRecord, *, default_enrichment: bool = False) -> dict[str, Any]:
    """The rendering of a root read as `record`'s options state, with `columns` and `groupby.by`
    sorted.

    dfo-apis tells two request roots apart by their JSON before it sorts them, so an unsorted root
    and the same root from a stored recipe would be two roots of one frame, and the recipe's key
    would not match. With `default_enrichment`, a plain record leaves `columns` out, so dfo-apis
    adds the default enrichment.
    """
    rendering: dict[str, Any] = {
        "without_party_totals": record.options.get("without_party_totals") is True,
        "columns": sorted(set(record.options.get("columns") or ())),
    }
    if (groupby := record.options.get("groupby")) is not None:
        rendering["groupby"] = normal_groupby(groupby)
    if default_enrichment and rendering == {"without_party_totals": False, "columns": []}:
        del rendering["columns"]
    return rendering


def unread_options(record: MintRecord) -> list[str]:
    return sorted(set(record.options) - ROOT_READ_OPTIONS)


@dataclass(frozen=True, kw_only=True)
class FrameRendering:
    record: MintRecord

    @property
    def rendering(self) -> dict[str, Any]:
        return root_rendering(self.record)

    @property
    def summed(self) -> bool:
        return "groupby" in self.rendering

    @property
    def default_rows(self) -> bool:
        """Columns do not count, since they add cells to the same rows."""
        return not self.summed and not self.rendering["without_party_totals"]


async def write_mint_record(record: MintRecord, *, logger: logging.Logger) -> bool:
    """Write `record` and report whether the store took it within `RECORD_WRITE_TIMEOUT_S`.

    Every writer comes through here. A record whose dataset pair stands for a `/v2` version is not
    written, because a stored record decides first and would send the version's frames to a version
    1 reader. Nor is one whose pair could not be told: a missing record reads through dfo-apis
    later, and a wrong one stands.
    """
    version = await version_of(record.dataset, logger=logger)
    if isinstance(version, StoreUnread | NameUnread | VersionUnverified):
        logger.warning(
            "mint record of %s/%s not written: whether its dataset %s is a /v2 version is unread",
            record.frame.spec_id,
            record.frame.content_version,
            record.dataset.content_version,
        )
        return False
    if version is not None:
        logger.info(
            "mint record of %s/%s not written: its dataset is the /v2 version %s",
            record.frame.spec_id,
            record.frame.content_version,
            version.content_version,
        )
        return False
    try:
        async with asyncio.timeout(RECORD_WRITE_TIMEOUT_S):
            await get_store().put_mint_record(record)
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning(
            "mint record of %s/%s unstored",
            record.frame.spec_id,
            record.frame.content_version,
            exc_info=True,
        )
        return False
    return True


async def record_bare_read(spec_id: str, content_version: str, *, logger: logging.Logger) -> None:
    """Write the default rendering's record for the pair dfo-apis resolved a bare `spec_id` to.

    The store keeps the first record under a pair. No frame was read, so there is no
    `stat_var_count`.
    """
    try:
        pair = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return
    await write_mint_record(
        MintRecord(frame=pair, dataset=pair, options=dict(DEFAULT_MINT_OPTIONS)), logger=logger
    )
