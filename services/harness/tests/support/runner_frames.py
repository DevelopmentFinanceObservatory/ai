"""A frame held as `get_data` holds a fetched one, for the harness tests to read."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.store import MaterialisationStore
from common.materialisation.trace import StoredFrameTrace
from dfo_frame_grammar import Frame, canonical_frame_bytes


def dataset_version(ref: FrameRef, frame: Frame) -> FrameRef:
    """The dataset version `hold_root` states for `frame` held under `ref`: `ref`'s
    dataset at the version its canonical bytes name."""
    digest = hashlib.sha256(canonical_frame_bytes(frame)).hexdigest()[:32]
    return FrameRef(spec_id=ref.spec_id, content_version=f"cv_{digest}")


async def hold_root(
    store: MaterialisationStore,
    ref: FrameRef,
    *,
    frame: Frame,
    trace: StoredFrameTrace,
    options: Mapping[str, Any] = DEFAULT_MINT_OPTIONS,
    writer: str = "tests",
) -> None:
    """Hold `frame` under `ref` as `get_data` holds a fetched frame, with the mint
    record naming its dataset version (`dataset_version`) and the mint `options` it
    was fetched with: its columns, party-total cut and groupby, which a verb sends
    as the root's rendering. The frame is held under that version too."""
    dataset = dataset_version(ref, frame)
    await store.put(ref, frame=frame, trace=trace, writer=writer)
    await store.put(dataset, frame=frame, trace=trace, writer=writer)
    await store.put_mint_record(MintRecord(frame=ref, dataset=dataset, options=dict(options)))
