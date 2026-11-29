"""Every refusal data-mcp can build renders to the bytes recorded in
`golden_refusals.json`: `content`, `structuredContent`, `_meta` and `isError`,
and the validation-error text a refusal detail carries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.refusal import render_validation_errors_without_input as render_validation_errors
from data_mcp.tool_errors import ToolErrorCode, ToolRefusal, to_tool_result
from pydantic import BaseModel, ValidationError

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


def _validation_errors() -> list[ValidationError]:
    errors = []
    for payload in ({}, {"name": 1, "count": "x" * 200, "flag": "?", "ratio": "a"}):
        try:
            _Row.model_validate(payload)
        except ValidationError as exc:
            errors.append(exc)
    return errors


def recorded() -> dict[str, str]:
    out: dict[str, str] = {}
    variants: dict[str, dict[str, Any]] = {
        "plain": {},
        "delay": {"retry_after_s": 2.5},
        "upstream": {"upstream_code": "some_code"},
        "trace": {"trace_id": "abc", "capability_version": "v1"},
        "all": {"retry_after_s": 1.0, "upstream_code": "u", "capability_version": "v2"},
    }
    fixes = {
        "empty": {},
        "retryable": {"retryable": True},
        "alternatives": {"issues": [{"alternatives": ["a"]}]},
        "no_alternatives": {"issues": [{"alternatives": []}]},
    }
    for code in ToolErrorCode:
        for vname, variant in variants.items():
            for fname, fix in fixes.items():
                if fname != "empty" and code is not ToolErrorCode.DEFAULT_FACET_UNDEFINED:
                    continue
                refusal = ToolRefusal(
                    code=code, message=f"Message for {code.value}. é", fix=fix, **variant
                )
                out[f"{code.value}/{vname}/{fname}"] = _dump(to_tool_result(refusal))
        refusal = ToolRefusal(code=code, message="m", fix={"k": 1})
        out[f"{code.value}/preamble"] = _dump(
            to_tool_result(refusal, preamble="Resolved two of three.")
        )
    for index, exc in enumerate(_validation_errors()):
        out[f"validation/{index}"] = render_validation_errors(exc)
    return out


def test_refusals_match_golden() -> None:
    golden = json.loads(GOLDEN.read_text())
    assert recorded() == golden
    assert {k for k in golden if "/" in k and not k.startswith("validation")} >= {
        f"{code.value}/plain/empty" for code in ToolErrorCode
    }
