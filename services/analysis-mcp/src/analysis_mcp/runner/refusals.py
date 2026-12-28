"""Interpret the shared frame record verdict for analysis tools."""

from __future__ import annotations

from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import RecordVerdict, Verdict

from analysis_mcp.errors.refusal import ToolRefusal


def record_refusal(ref: FrameRef, read: RecordVerdict) -> ToolRefusal | None:
    """The refusal every reader of the `spec_` frame `ref` gives for the verdict `read`
    (`common.materialisation.records.record_verdict.verdict_of`), `None` for `READ` and `SEND_AS_GIVEN`, which
    each reader answers on its own."""
    spec_id, content_version = ref.spec_id, ref.content_version
    match read.verdict:
        case Verdict.READ | Verdict.SEND_AS_GIVEN:
            return None
        case Verdict.UNKNOWN_RENDERING:
            return ToolRefusal.rendering_not_recorded(
                spec_id=spec_id, content_version=content_version, options=read.options
            )
        case Verdict.UNDECODABLE:
            # A record that does not decode reads the same on every retry.
            return ToolRefusal.frame_integrity_failed(
                spec_id=spec_id, content_version=content_version, reason=read.reason or ""
            )
        case Verdict.RETRY:
            return ToolRefusal.frame_store_unavailable(
                spec_id=spec_id,
                content_version=content_version,
                retry_after_s=DEFAULT_RETRY_AFTER_S,
                service=read.service or "frame-store",
            )
        case Verdict.GONE:
            return ToolRefusal.frame_file_gone(spec_id=spec_id, content_version=content_version)
        case Verdict.REVOKED:
            return ToolRefusal.frame_revoked(spec_id=spec_id, content_version=content_version)
