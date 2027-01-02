"""Contract tests: the `Assembler` protocol and the types that cross it.

The echo fake exists to pin the contract itself: assigning it to an
`Assembler`-typed name makes conformance a lint failure.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from common.mcp.meta_keys import RESOLVED_PAYLOAD_META_KEY
from common.mcp.refusal import RetryMode
from presentation_mcp.assembler.contract import (
    Assembler,
    Caller,
    Refusal,
    WriteReply,
    period_members,
)

RELEASE: dict[str, Any] = {"schema_version": 1, "catalog_version": "2026.8.0"}


class _EchoAssembler:
    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
        content_keyed: bool = False,
    ) -> WriteReply | Refusal:
        return WriteReply(
            component_id="cmp_1",
            revision=1,
            fact_summary={"intent": dict(intent), "caller": caller},
        )

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        caller: Caller,
    ) -> WriteReply | Refusal:
        return Refusal(
            error="unknown_component",
            retry=RetryMode.DO_NOT_RETRY,
            detail=f"no component {component_id!r}",
        )

    async def get_frame_view(
        self,
        *,
        frame_ref: Mapping[str, Any],
        dimension: str | None = None,
        query: str | None = None,
        rebuild_lost_frames: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        return {
            "frame_ref": dict(frame_ref),
            "dimension": dimension,
            "query": query,
        }

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        return {"component_id": component_id, "revision": revision}

    async def release(self) -> Mapping[str, Any]:
        return RELEASE


# The point of the fake: this assignment fails `just lint` if the fake and
# the protocol ever drift apart.
ASSEMBLER: Assembler = _EchoAssembler()


def test_caller_values_match_the_wire() -> None:
    assert [caller.value for caller in Caller] == ["external", "first_party"]


def test_retry_mode_values_match_the_wire() -> None:
    assert [mode.value for mode in RetryMode] == [
        "correct_and_retry",
        "refresh_then_retry",
        "retry_after_delay",
        "do_not_retry",
    ]


def test_resolved_payload_meta_key_matches_the_wire() -> None:
    # The harness reads the envelope from `_meta` by this exact key.
    assert RESOLVED_PAYLOAD_META_KEY == "org.one.dfo/resolved_payload"


_WELL_FORMED = {
    "period_mode": "rolling",
    "period_start": "2020",
    "period_end": "2024",
    "latest_periods": 5,
    "period_grain": "year",
}


@pytest.mark.parametrize("member", sorted(_WELL_FORMED))
@pytest.mark.parametrize("value", [["rolling"], {"year": 1}, 2.5], ids=["list", "dict", "number"])
def test_period_members_leave_out_a_malformed_member_and_keep_the_rest(
    member: str, value: object
) -> None:
    """A platform reply's malformed period member is left out without raising, so a
    committed write never fails on it. The window's two ends go together."""
    kept = period_members({**_WELL_FORMED, member: value})

    paired = {"period_start", "period_end"} if member in ("period_start", "period_end") else set()
    assert kept == {
        key: one for key, one in _WELL_FORMED.items() if key != member and key not in paired
    }
