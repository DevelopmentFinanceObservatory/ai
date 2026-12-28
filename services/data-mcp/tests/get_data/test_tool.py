"""Tests for the `get_data` tool's local argument checks and the flow-frame column check
every registered frame passes. The version read, the background version request and a
recorded root read again are `test_version_path.py`'s."""

from __future__ import annotations

import httpx2
import pytest
from data_mcp.frames.fetch import FLOW_PARTY_ROLE_COLUMNS, kind_columns_refusal
from data_mcp.server import mcp
from fastmcp import Client
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.get_data_tool import _call_get_data


@pytest.mark.parametrize("spec_id", ["not-a-spec-id", "spec_short"])
async def test_a_malformed_spec_id_is_rejected_locally(spec_id: str) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("get_data", {"spec_id": spec_id}, raise_on_error=False)

    assert result.is_error is True


@pytest.mark.parametrize(
    "argument",
    [{"resolved_stat_var_dcids": ["Count_Person"]}, {"without_party_totals": True}],
    ids=["member-list", "party-total-cut"],
)
async def test_an_argument_the_tool_does_not_take_is_refused_before_any_call(
    argument: dict[str, object],
) -> None:
    """apis resolves a family's members itself and takes no list, and a stored dataset's
    definition states its own party totals."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a refused argument must not reach dfo-apis")

    result = await _call_get_data(handler, {"spec_id": "spec_" + "a" * 32, **argument})

    assert result.is_error is True


@pytest.mark.parametrize("role", sorted(FLOW_PARTY_ROLE_COLUMNS))
def test_a_frame_holding_a_flow_party_role_without_its_kind_column_is_refused(
    role: str,
) -> None:
    refusal = kind_columns_refusal([role, "value"], frame="the frame")

    assert refusal is not None
    assert refusal.code == "upstream_error"
    assert kind_columns_refusal([role, f"{role}_party_kind"], frame="the frame") is None
