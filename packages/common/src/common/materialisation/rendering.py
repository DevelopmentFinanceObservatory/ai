"""The rendering a `spec_` frame holds, as its mint record states it.

A frame recovered at its Spec's newest version, or exported from the dataset version
its record names, must hold the rows the caller's frame holds. Those rows depend on
the frame's rendering: a `groupby` sums them and `without_party_totals` cuts them.
`get_data` stores no mint record. Three callers write one through `write_mint_record`:
`record_bare_read` for the pair dfo-apis resolved a bare `spec_id` to, analysis-mcp's
`runner.tree.record_spec_reads` for the Spec roots a runner recipe read, and
presentation-mcp's `assembler.refusals._record_moved_pair` for a record a frame refresh
moved. dfo-apis names the frame of every file a mint lists, so a pair with no stored
record reads through its name (`records.legacy.named_record`). A pair neither names is
one whose rendering nobody can state.

`FrameRendering` states how a root of the frame is read from a record that stands. What
each reader does with a frame's record, or with the outcome of reading one, is
`record_verdict.verdict_of`.

A pair dfo-apis resolved a bare `spec_id` to is the dataset version itself, so
`record_bare_read` writes the default rendering's record for it. A public verb reading a
record of the plain rendering leaves `columns` out of its root, so dfo-apis adds the
enrichment the version's roles take, and a Studio call reads the plain frame
(`root_rendering`).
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

# The mint options a root is read with: the frame-layout Parquet, its enrichment
# columns, the party-total cut and the groupby of a breakdown or a sum (dfo-apis
# `analysis_roots.dataset_root`).
ROOT_READ_OPTIONS = frozenset(
    {"format", "bundle", "layout", "columns", "without_party_totals", "groupby"}
)


# How long a reply waits on the store for a best-effort record write.
RECORD_WRITE_TIMEOUT_S = 2.0


def root_rendering(record: MintRecord, *, default_enrichment: bool = False) -> dict[str, Any]:
    """The rendering of a root read as `record`'s options state, its `columns` sorted
    and each listed once and its `groupby.by` sorted, as dfo-apis keeps a root's
    rendering (`analysis_roots.mint_options`), a record written before `get_data`
    sorted `by` included. dfo-apis tells two request roots apart by their
    JSON before it sorts them (`analysis.merged_roots`), so a root in the record's
    order and the same root read from a stored recipe would be two roots of one
    frame, and the recipe of a call reading both would not be the one its key
    names. With `default_enrichment`, a record of the plain rendering leaves
    `columns` out, which takes the default enrichment (dfo-apis
    `RootRendering.columns`)."""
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
    """The options of `record` no root is read with, sorted."""
    return sorted(set(record.options) - ROOT_READ_OPTIONS)


@dataclass(frozen=True, kw_only=True)
class FrameRendering:
    """The rendering `record` states for its frame."""

    record: MintRecord

    @property
    def rendering(self) -> dict[str, Any]:
        """The rendering a root of this frame is read with."""
        return root_rendering(self.record)

    @property
    def summed(self) -> bool:
        """Whether the frame's rows are a `groupby` sum."""
        return "groupby" in self.rendering

    @property
    def default_rows(self) -> bool:
        """Whether the frame holds the rows of a Spec read with no rendering. Its
        columns do not count: they add cells to the same rows."""
        return not self.summed and not self.rendering["without_party_totals"]


async def write_mint_record(record: MintRecord, *, logger: logging.Logger) -> bool:
    """Write `record`, reporting whether the store took it within
    `RECORD_WRITE_TIMEOUT_S`, for a reply that stands either way. A failed write is
    logged on `logger`, the caller's own.

    A record whose dataset pair stands for a `/v2` version (`holder.version_of`) is not
    written: a `/v2` version has no mint record, and one written would send its frames
    to a version 1 reader, since a stored record decides first
    (`holder.frame_mint_record`). Nor is one whose dataset pair that read could not tell,
    since a missing record reads through dfo-apis later and a wrong one stands.
    The version read keeps its own bound (`record_lookup.served_version`). Every writer
    comes through here, so every stored record names a v1 dataset pair."""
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
        # Broad on purpose, as `holder.frame_mint_record` reads it. The store's failures belong
        # to its backend.
        logger.warning(
            "mint record of %s/%s unstored",
            record.frame.spec_id,
            record.frame.content_version,
            exc_info=True,
        )
        return False
    return True


async def record_bare_read(spec_id: str, content_version: str, *, logger: logging.Logger) -> None:
    """Write the mint record of the pair dfo-apis resolved a bare `spec_id` to, the
    default rendering of that dataset pair, through `write_mint_record`, which writes
    none for a `/v2` version. A value that is no pair writes nothing. The store keeps the
    first record under a pair, so a record already held stands. No frame was read, so the
    record has no `stat_var_count`."""
    try:
        pair = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return
    await write_mint_record(
        MintRecord(frame=pair, dataset=pair, options=dict(DEFAULT_MINT_OPTIONS)), logger=logger
    )
