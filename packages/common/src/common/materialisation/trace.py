"""The trace shapes `MaterialisationStore` reads and writes.

`common` never imports `analysis_mcp`, so its `Trace` satisfies `StoredFrameTrace` structurally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class StoredFrameTrace(Protocol):
    @property
    def upstream_trace(self) -> dict[str, Any]: ...

    @property
    def frame_content_version(self) -> str:
        """The frame-grammar `cv_` of the stored frame's rows."""
        ...


# The format of a trace written now, whose `v2_version` is authoritative, and of one stored before
# it had the member.
TRACE_FORMAT_VERSION = 2
LEGACY_TRACE_FORMAT = 1


@dataclass(frozen=True, kw_only=True)
class MaterialisationTrace:
    """The trace of a frame that no toolkit verb computed.

    Every member with a default is unset on a trace stored before it was kept.
    `dataset_content_version`, `options`, `enrichment_stamp` and `artifact_digest` are what
    `frame_ref_for` derived the frame's pair from. `v2_version` marks a frame read from a `/v2`
    dataset version, which has no mint record. A legacy `format_version` cannot say. `derivation` is
    what a derived dataset's version states about how it was made. `rendered_content_version` is the
    `cv_` of a rendering's rows, which its pair does not hash, recorded only while the store checks
    content versions on read.
    """

    upstream_trace: dict[str, Any]
    spec_id: str
    content_version: str
    options: dict[str, Any] | None = None
    enrichment_stamp: str | None = None
    artifact_digest: str | None = None
    dataset_content_version: str | None = None
    rendered_content_version: str | None = None
    derivation: dict[str, Any] | None = None
    v2_version: bool = False
    format_version: int = TRACE_FORMAT_VERSION

    @property
    def frame_content_version(self) -> str:
        """A rendering's `rendered_content_version` when recorded. For the canonical frame it is
        `content_version`, minted upstream from the rows.
        """
        return self.rendered_content_version or self.content_version
