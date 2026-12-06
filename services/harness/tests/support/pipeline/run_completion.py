"""A publisher stand-in that fails once, and the replay key of run-completion tests."""

from __future__ import annotations

from common.materialisation.frame_ref import FrameRef
from harness.pipeline.execution.completion import FramePublished, PublishFault

REPLAY_KEY = "rpk_" + "e" * 64


class FlakyPublisher:
    """Refuses with a wait until `fixed`, then publishes."""

    def __init__(self) -> None:
        self.fixed = False
        self.frames: list[FrameRef] = []

    async def __call__(self, frame: FrameRef) -> FramePublished | PublishFault:
        self.frames.append(frame)
        if self.fixed:
            return FramePublished(replay_key=REPLAY_KEY)
        return PublishFault(
            code="service_unavailable", reason="busy", retryable=True, retry_after_s=0.01
        )
