"""Frames, a recording executor and mint records for the `run_steps` macro tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.steps.run import FrameState
from mcp.types import TextContent

ETH = {"spec_id": "spec_" + "7" * 32, "content_version": "cv_" + "7" * 32}
PROVIDER = "financingProvider"
RECIPIENT = "financingRecipient"


def state_source(state: FrameState | None) -> Callable[[Mapping[str, str]], Any]:
    """A `StateOf` that reads `state` for every frame."""

    async def state_of(frame: Mapping[str, str]) -> FrameState | None:
        return state

    return state_of


def ops_frame(n: int) -> dict[str, str]:
    return {"spec_id": "ops_" + str(n) * 32, "content_version": "ocv_" + str(n) * 32}


class RecordingExecutor:
    """An executor answering each tool from `answers`, a frame each call otherwise, and
    recording every call it ran."""

    def __init__(self, answers: Mapping[str, Any] | None = None) -> None:
        self.answers = dict(answers or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        answer = self.answers.get(tool)
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, OpResult):
            return answer
        if isinstance(answer, dict):
            # A view, sent as JSON text and as `structuredContent`, as `describe_frame`
            # sends one.
            text = json.dumps(answer)
            return OpResult(
                op=tool,
                content=[TextContent(type="text", text=text)],
                structured_content=answer,
                expansion=(tool,),
            )
        return OpResult(
            op=tool,
            content=[TextContent(type="text", text=f"{tool} digest")],
            frame_ref=ops_frame(len(self.calls)),
            expansion=(tool,),
        )

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


DIGEST = "sha256:" + "d" * 64
RENDERING = {"spec_id": ETH["spec_id"], "content_version": "cv_" + "a" * 32}


def rendering_record(frame: Mapping[str, str], digest: str | None) -> MintRecord:
    """The mint record of a rendering of `ETH`'s dataset version fetched with columns,
    read from the file `digest` names."""
    return MintRecord(
        frame=FrameRef.model_validate(frame),
        dataset=FrameRef.model_validate(ETH),
        options={"columns": ["financingProvider"]},
        artifact_digest=digest,
    )
