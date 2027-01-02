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
    """Store `frame` under `ref` and under its dataset version, as `get_data` stores a fetched
    frame. A verb sends the mint `options` as the root's rendering.
    """
    dataset = dataset_version(ref, frame)
    await store.put(ref, frame=frame, trace=trace, writer=writer)
    await store.put(dataset, frame=frame, trace=trace, writer=writer)
    await store.put_mint_record(MintRecord(frame=ref, dataset=dataset, options=dict(options)))
