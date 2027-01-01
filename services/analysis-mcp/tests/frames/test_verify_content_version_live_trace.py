"""The read check driven by the real registered deriver, which `test_gcs_store.py` in `common`
stubs.
"""

from __future__ import annotations

from dataclasses import replace

from analysis_mcp.frames.resolution import derive_frame_content_version
from analysis_mcp.frames.seed import plain_single_unit_frame
from common.materialisation.content_version import get_content_version_deriver
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.gcs import GcsMaterialisationStore
from dfo_frame_grammar import canonical_frame_bytes
from testkit.gcs import FakeBucket

from ..support.live_trace import live_shaped_trace

_BUCKET = "dev-fin-observatory-frames"


class _FakeStorageClient:
    def __init__(
        self,
        objects: dict[str, bytes] | None = None,
        metadata: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.objects: dict[str, bytes] = objects if objects is not None else {}
        self.metadata: dict[str, dict[str, str]] = metadata if metadata is not None else {}

    def bucket(self, name: str) -> FakeBucket:
        assert name == _BUCKET
        return FakeBucket(self.objects, self.metadata)

    def close(self) -> None:
        pass


async def test_get_verifies_a_live_shaped_trace_through_the_real_deriver() -> None:
    """`ref.content_version` is minted by `derive_frame_content_version`, since `get` checks a root
    reference's recomputed version against `ref` itself.
    """
    frame = plain_single_unit_frame()
    live_trace = live_shaped_trace("live_plain_single_unit", frame)
    content_version = derive_frame_content_version(frame=frame)
    ref = FrameRef(spec_id=live_trace.spec_id, content_version=content_version)
    trace = replace(live_trace, content_version=content_version)
    deriver = get_content_version_deriver()
    assert deriver is not None
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=_FakeStorageClient(),
        verify_content_version_on_read=True,
        derive_content_version=deriver,
    )

    await store.put(ref, frame=frame, trace=trace, writer="test")
    result = await store.get(ref)

    assert result is not None
    round_tripped_frame, round_tripped_trace = result
    assert canonical_frame_bytes(round_tripped_frame) == canonical_frame_bytes(frame)
    assert round_tripped_trace.upstream_trace == trace.upstream_trace
