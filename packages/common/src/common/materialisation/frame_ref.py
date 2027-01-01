"""The pair every surface in this platform calls a frame reference."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


# The pairing of `spec_id` and `content_version` is not enforced: an inconsistent pair matches no
# stored key, so it reaches the ordinary `frame_not_held` refusal and not a schema error.
class FrameRef(BaseModel):
    """Names one frame by the `{spec_id, content_version}` pair a tool reply gives.

    A data or analysis tool's reply gives both values. `spec_id` is a dataset's
    `spec_` id or an analysis result's `ops_` id, and `content_version` is the
    matching `cv_` or `ocv_` value.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^(?:spec|ops)_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^(?:cv|ocv)_[0-9a-f]{32}$")
