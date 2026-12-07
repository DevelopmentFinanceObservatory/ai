"""The `ToolResult` of a refusal, for data-mcp, analysis-mcp, presentation-mcp and the
harness's combined server. It lives apart from `common.mcp.refusal` because it imports
fastmcp, which `harness.wire` and `harness.pipeline.contracts` must not."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastmcp.tools import ToolResult

from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode, refusal_meta, refusal_text


def refusal_result(
    *,
    code: str,
    retry_mode: RetryMode,
    message: str,
    fix: dict[str, Any],
    retry_after_s: float | None = None,
    upstream_code: str | None = None,
    preamble: str | None = None,
    structured_extra: Mapping[str, Any] | None = None,
    structured_content: Mapping[str, Any] | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> ToolResult:
    """The `ToolResult` of a refusal: an error whose `content` is `refusal_text`, the
    message alone.

    `structured_content` is `{code, retry_mode, message, fix}`, then `retry_after_s`
    and `upstream_code` when set, then `structured_extra`, which raises `ValueError` when it holds one of those keys. A caller whose
    `structuredContent` is another shape, such as a view, passes it whole as
    `structured_content`; it then carries none of those fields. Passing both raises
    `ValueError`. `meta` is `refusal_meta` of `code` and `upstream_code`, the
    envelope's `retry_mode` and `fix`, and `retry_after_s` when set, so a reader has
    the envelope whatever `structuredContent` holds, with `meta_extra` added to the
    refusal's entry; `meta_extra` holding one of those keys raises `ValueError`.
    """
    if structured_content is not None and structured_extra is not None:
        raise ValueError("pass structured_content or structured_extra, not both")
    stated = {"code", "upstream_code", "retry_mode", "fix", "retry_after_s"}
    if meta_extra and stated & meta_extra.keys():
        raise ValueError("meta_extra cannot carry a key of the refusal's envelope")
    meta = refusal_meta(code=code, upstream_code=upstream_code)
    meta[REFUSAL_META_KEY] |= {"retry_mode": retry_mode.value, "fix": fix} | (
        {} if retry_after_s is None else {"retry_after_s": retry_after_s}
    )
    if meta_extra:
        meta[REFUSAL_META_KEY] |= meta_extra
    if structured_content is None:
        envelope = {"code", "retry_mode", "message", "fix", "retry_after_s", "upstream_code"}
        if structured_extra and envelope & structured_extra.keys():
            raise ValueError("structured_extra cannot carry a key of the envelope")
        structured_content = (
            {"code": code, "retry_mode": retry_mode.value, "message": message, "fix": fix}
            | ({} if retry_after_s is None else {"retry_after_s": retry_after_s})
            | ({} if upstream_code is None else {"upstream_code": upstream_code})
            | dict(structured_extra or {})
        )
    return ToolResult(
        content=refusal_text(message, preamble=preamble),
        structured_content=dict(structured_content),
        meta=meta,
        is_error=True,
    )
