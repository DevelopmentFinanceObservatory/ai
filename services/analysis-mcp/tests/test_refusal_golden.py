"""Every refusal analysis-mcp can build renders to the bytes recorded in
`golden_refusals.json`: `content`, `structuredContent`, `_meta` and `isError`,
and the validation-error text of an `op_spec_invalid` refusal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis_mcp.tool_errors import RetryMode, ToolErrorCode, ToolRefusal, to_tool_result
from analysis_mcp.tool_pipeline import build_op_spec_or_refusal
from pydantic import BaseModel

GOLDEN = Path(__file__).with_name("golden_refusals.json")


def _dump(result) -> str:
    return json.dumps(
        {
            "content": [block.model_dump() for block in result.content],
            "structured": result.structured_content,
            "meta": result.meta,
            "is_error": result.is_error,
        },
        ensure_ascii=False,
    )


class _Row(BaseModel):
    name: str
    count: int
    flag: bool
    ratio: float
    tags: list[int]
    nested: dict[str, int]
    extra: int


def recorded() -> dict[str, str]:
    out: dict[str, str] = {}
    variants: dict[str, dict[str, Any]] = {
        "plain": {},
        "delay": {"retry_after_s": 2.5},
        "upstream": {"upstream_code": "some_code"},
        "all": {"retry_after_s": 1.0, "upstream_code": "u"},
    }
    for code in ToolErrorCode:
        for vname, variant in variants.items():
            refusal = ToolRefusal(
                code=code, message=f"Message for {code.value}. é", fix={"k": [1]}, **variant
            )
            out[f"{code.value}/{vname}"] = _dump(to_tool_result(refusal))
        refusal = ToolRefusal(code=code, message="m", fix={})
        out[f"{code.value}/preamble"] = _dump(to_tool_result(refusal, preamble="Partial."))
    for mode in (None, *RetryMode):
        for code in ("runner_code", ToolErrorCode.UPSTREAM_ERROR):
            refusal = ToolRefusal(
                code=code, message="m", fix={}, runner_retry_mode=mode, retry_after_s=3.0
            )
            out[f"runner/{code}/{mode}"] = _dump(to_tool_result(refusal))
    for index, payload in enumerate(
        ({}, {"name": 1, "count": "x" * 200, "flag": "?", "ratio": "a"})
    ):
        result = build_op_spec_or_refusal(lambda payload=payload: _Row.model_validate(payload))
        out[f"validation/{index}"] = _dump(result)
    return out


def test_refusals_match_golden() -> None:
    golden = json.loads(GOLDEN.read_text())
    assert recorded() == golden
    assert all(f"{code.value}/plain" in golden for code in ToolErrorCode)
