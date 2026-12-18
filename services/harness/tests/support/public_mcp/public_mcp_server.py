"""The stand-in platform, recorded release and shared helpers of the public MCP tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, override

import pytest
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode
from harness.public_mcp.ops.answers import as_tool_result
from harness.public_mcp.ops.executor import OpResult
from presentation_mcp import server
from presentation_mcp.assembler.contract import Caller, Refusal, WriteReply

from ..resolved_revision import resolved_revision

TOKEN = "test-token"
COMBINED = "/mcp/"


# The least release document presentation-mcp's lifespan admits and assembles
# its tool schemas from: one member type whose shared `$defs` carries a
# `frame_ref`, and the four chart limits.
STUB_RELEASE: dict[str, Any] = {
    "schema_version": 1,
    "catalog_version": "test",
    "intent_schemas_tolerant": {
        "line_chart": {
            "$defs": {
                "frame_ref": {
                    "type": "object",
                    "properties": {
                        "spec_id": {"type": "string"},
                        "content_version": {"type": "string"},
                    },
                }
            },
            "type": "object",
            "properties": {
                "type": {"const": "line_chart"},
                "frame_ref": {"$ref": "#/$defs/frame_ref"},
            },
        }
    },
    "limits": {
        "MAX_LINE_CHART_SERIES": 8,
        "MAX_SERIES_PER_COMPONENT": 24,
        "MAX_TABLE_ROWS": 2000,
        "MAX_POINTS_PER_SERIES": 500,
    },
}


class StubPlatform:
    """Stands in for `presentation_mcp.assembler.client.PlatformAssembler`: serves `STUB_RELEASE`,
    mints `cmp_1` and its write token for any create, refuses `not_found` for
    any revise, and answers any describe `transient_unavailable`, as the
    assembler does when the platform cannot be reached."""

    def __init__(self, *, settings: object, auth: object = None) -> None:
        del settings, auth

    async def release(self) -> dict[str, Any]:
        return STUB_RELEASE

    async def create_component(
        self,
        *,
        intent: dict[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
        content_keyed: bool = False,
    ) -> WriteReply:
        del intent, caller, rebuild_lost_frames, content_keyed
        return WriteReply(
            component_id="cmp_1",
            revision=1,
            fact_summary={},
            resolved_payload=resolved_revision("line_chart", component_id="cmp_1", revision=1),
            write_token="cmw_stub1",
        )

    async def revise_component(
        self, *, component_id: str, patch: dict[str, Any], write_token: str, caller: Caller
    ) -> Refusal:
        del patch, write_token, caller
        return Refusal(
            error="not_found",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=f"Component {component_id!r} is not held by this assembler.",
            fix="Use an id a previous reply returned.",
        )

    async def get_component(self, *, component_id: str, revision: int | None) -> Refusal:
        del component_id, revision
        return Refusal(
            error="transient_unavailable",
            retry=RetryMode.RETRY_AFTER_DELAY,
            detail="The platform call failed before a response arrived.",
        )

    async def aclose(self) -> None:
        pass


_SERVICES = Path(__file__).resolve().parents[4]
# presentation-mcp's recorded release document, whose `write_component` schema is the
# size the deployed one is.
RECORDED_RELEASE = _SERVICES / "presentation-mcp/tests/fixtures/release.json"


def recorded_release_platform() -> type[StubPlatform]:
    """`StubPlatform` serving `RECORDED_RELEASE`, so the children's tools mount at
    their deployed size."""
    release = json.loads(RECORDED_RELEASE.read_text())

    class RecordedPlatform(StubPlatform):
        @override
        async def release(self) -> dict[str, Any]:
            return release

    return RecordedPlatform


@pytest.fixture(autouse=True)
def serve_recorded_release(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "PlatformAssembler", recorded_release_platform())


def envelope_of(result: Any) -> dict[str, Any]:
    """The refusal envelope of `result`: `code`, `retry_mode`, `fix` and
    `retry_after_s` when set, from its `_meta` (`REFUSAL_META_KEY`), or from its
    `structuredContent` where a result read before the public parent shapes it holds
    them there alone. A child's refusal `ChildExecutor` answers is read as a public
    tool of the child's name answers it (`as_tool_result`)."""
    if isinstance(result, OpResult):
        result = as_tool_result(result, tool=result.op, accepted=())
    meta = (getattr(result, "meta", None) or {}).get(REFUSAL_META_KEY) or {}
    stated = meta if "fix" in meta else getattr(result, "structured_content", None) or {}
    return {
        key: stated[key] for key in ("code", "retry_mode", "fix", "retry_after_s") if key in stated
    }


_DATA_FIXTURES = _SERVICES / "data-mcp" / "tests" / "fixtures"


def minted_with_a_scalar_rank_by() -> tuple[dict[str, Any], bytes]:
    """data-mcp's recorded every-party mint and its kinds frame, stating a `rank` whose
    `rank_by` is one column where the public `rank` takes a list."""
    manifest = json.loads(
        (_DATA_FIXTURES / "get_data" / "mint_crs_health_every_party.json").read_text()
    )["kinds"]["manifest"]
    manifest["move_facts"] = {
        "version": 2,
        "rows": manifest["coverage"]["rows"],
        "periods": {"count": 1, "first": "2023", "last": "2023", "complete_through": "2023"},
        "units": 1,
        "stat_vars": 1,
        "facets_uniform": True,
        "additive_across_entities": True,
        "dimensionless": False,
        "ordinal": False,
        "composed_unit": False,
        "summed_read": None,
        "sum_all": None,
        "roles": None,
        "calls": [
            {
                "verb": "rank",
                "arguments": {
                    "rank_by": "financingProvider",
                    "aggregation": "sum",
                    "window_start": "2023",
                    "window_end": "2023",
                },
                "code": None,
            }
        ],
    }
    frame = (_DATA_FIXTURES / "get_data" / "mint_crs_health_every_party_kinds.parquet").read_bytes()
    return manifest, frame
