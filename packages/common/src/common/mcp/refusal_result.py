"""The `ToolResult` of a refusal, for data-mcp, analysis-mcp, presentation-mcp and the
harness's combined server. It lives apart from `common.mcp.refusal` because it imports
fastmcp, which `harness.wire` and `harness.pipeline.contracts` must not."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastmcp.tools import ToolResult

from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RefusalEnvelope, refusal_meta, refusal_text


def refusal_result(
    envelope: RefusalEnvelope,
    *,
    preamble: str | None = None,
    structured_extra: Mapping[str, Any] | None = None,
    structured_content: Mapping[str, Any] | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> ToolResult:
    """The `ToolResult` of the refusal `envelope`: an error whose `content` is
    `refusal_text`, the message alone.

    `structured_content` is `envelope.structured()`, then `structured_extra`, which
    raises `ValueError` when it holds one of the envelope's keys. A caller whose
    `structuredContent` is another shape, such as a view, passes it whole as
    `structured_content`; it then carries none of the envelope's fields. Passing both
    raises `ValueError`. `meta` is `refusal_meta` of the envelope's `code` and
    `upstream_code`, its `retry_mode` and `fix`, and `retry_after_s` when set, so a
    reader has the envelope whatever `structuredContent` holds, with `meta_extra` added
    to the refusal's entry; `meta_extra` holding one of those keys raises `ValueError`.
    """
    if structured_content is not None and structured_extra is not None:
        raise ValueError("pass structured_content or structured_extra, not both")
    stated = {"code", "upstream_code", "retry_mode", "fix", "retry_after_s"}
    if meta_extra and stated & meta_extra.keys():
        raise ValueError("meta_extra cannot carry a key of the refusal's envelope")
    meta = refusal_meta(code=envelope.code, upstream_code=envelope.upstream_code)
    meta[REFUSAL_META_KEY] |= {"retry_mode": envelope.retry_mode.value, "fix": envelope.fix} | (
        {} if envelope.retry_after_s is None else {"retry_after_s": envelope.retry_after_s}
    )
    if meta_extra:
        meta[REFUSAL_META_KEY] |= meta_extra
    if structured_content is None:
        keys = {"code", "retry_mode", "message", "fix", "retry_after_s", "upstream_code"}
        if structured_extra and keys & structured_extra.keys():
            raise ValueError("structured_extra cannot carry a key of the envelope")
        structured_content = envelope.structured() | dict(structured_extra or {})
    return ToolResult(
        content=refusal_text(envelope.message, preamble=preamble),
        structured_content=dict(structured_content),
        meta=meta,
        is_error=True,
    )
