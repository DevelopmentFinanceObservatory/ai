"""Every refusal presentation-mcp can build renders to the bytes recorded in
`golden_refusals.json`: `content`, `structuredContent`, `_meta` and `isError`."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from presentation_mcp import server
from presentation_mcp.platform_contract import Refusal, RetryMode

GOLDEN = Path(__file__).with_name("golden_refusals.json")

_CODES = (
    "frame_ref_incomplete",
    "internal_error",
    "over_ceiling",
    "publish_not_configured",
    "rendering_not_recorded",
    "request_invalid",
    "resource_exhausted",
    "service_unavailable",
    "transient_unavailable",
)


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


def recorded() -> dict[str, str]:
    out: dict[str, str] = {}
    fixes = {"none": None, "text": "Narrow the request", "mapping": {"values": [1, 2]}}
    with patch.dict(server._accepted_arguments, {"write_tool": ("intent", "frame_ref")}):
        for code in _CODES:
            for mode in RetryMode:
                for fname, fix in fixes.items():
                    for pname, pointer in {
                        "none": None,
                        "arg": "/intent/x",
                        "other": "/body",
                    }.items():
                        refusal = Refusal(
                            error=code,
                            retry=mode,
                            detail="the detail é",
                            fix=fix,
                            pointer=pointer,
                            retry_after_s=4.0 if mode is RetryMode.RETRY_AFTER_DELAY else None,
                            limit_name="MAX_LINE_CHART_SERIES"
                            if code == "resource_exhausted"
                            else None,
                        )
                        key = f"{code}/{mode.value}/{fname}/{pname}"
                        out[key] = _dump(server._refusal_result(refusal, tool="write_tool"))
        refusal = Refusal(error="over_ceiling", retry=RetryMode.DO_NOT_RETRY, detail="d")
        out["view"] = _dump(
            server._refusal_result(refusal, tool="t", view={"kind": "view", "n": 1})
        )
    return out


def test_refusals_match_golden() -> None:
    golden = json.loads(GOLDEN.read_text())
    assert recorded() == golden
    assert len(golden) > 300
