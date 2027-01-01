"""Apart from `common.mcp.refusal` because it imports fastmcp, which `harness.wire` and
`harness.pipeline.contracts` must not.
"""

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
    """The error `ToolResult` of `envelope`, whose `_meta` has the envelope whatever
    `structuredContent` contains.

    `structured_content` replaces the envelope's fields, for a caller whose `structuredContent` is
    another shape, such as a view. Raises `ValueError` when it is passed with `structured_extra`, or
    when `structured_extra` or `meta_extra` has one of the envelope's keys.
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
