"""Tests for what `refusal_for_v2_error` tells a model about a `/v2` problem: the argument
at fault, the platform's own words, and the code each problem refuses under."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from common.mcp.refusal import RetryMode
from data_mcp.refusals.codes import TOOL_ARGUMENTS, ToolErrorCode
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.refusals.v2_problem import refusal_for_v2_error
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from mcp.types import TextContent
from testkit.v2_contract import problem_response

pytestmark = pytest.mark.usefixtures("native_readers")


def _refusal(code: str, **members: Any) -> ToolRefusal:
    answered = problem_response(code, **{"detail": "Because.", **members})
    exc = UpstreamClient(settings=Settings())._to_upstream_error(answered)
    return refusal_for_v2_error(exc, tool="get_data")


@pytest.mark.parametrize("code", ["request_invalid", "invalid_role_ref", "role_incompatible"])
@pytest.mark.parametrize(
    ("pointer", "field"), [("/scope/entities/donor", "scope.entities.donor: "), (None, "")]
)
def test_an_argument_problem_names_the_tools_own_argument(
    code: str, pointer: str | None, field: str
) -> None:
    refusal = _refusal(code, **({} if pointer is None else {"pointer": pointer}))

    assert refusal.code == ToolErrorCode.REQUEST_INVALID
    assert refusal.retry_mode == RetryMode.CORRECT_AND_RETRY
    assert refusal.fix == {
        "tool": "get_data",
        "problems": [f"{field}«Because.»"],
        "accepted": list(TOOL_ARGUMENTS["get_data"]),
    }
    assert "Because." in refusal.message
    assert ("donor" in refusal.message) is (pointer is not None)


@pytest.mark.parametrize(
    ("code", "refused_as"),
    [
        ("facet_not_available", "facet_not_available"),
        ("default_facet_undefined", "default_facet_undefined"),
        ("too_many_rows", "over_ceiling"),
        ("open_role_unavailable", "open_role_unavailable"),
    ],
)
def test_a_problem_the_caller_can_mend_keeps_the_platforms_detail(
    code: str, refused_as: str
) -> None:
    refusal = _refusal(code)

    assert (refusal.code, refusal.retry_mode) == (refused_as, RetryMode.CORRECT_AND_RETRY)
    assert refusal.fix["detail"] == "«Because.»"
    assert "«Because.»" in refusal.message


def test_a_dataset_of_unconfirmed_indicators_says_so_in_its_remedy() -> None:
    refusal = _refusal("member_not_resolvable")

    assert refusal.code == ToolErrorCode.MEMBER_NOT_RESOLVABLE
    assert "indicators the platform cannot confirm" in refusal.fix["remedy"]


def test_a_total_that_does_not_add_offers_the_series_one_by_one() -> None:
    refusal = _refusal("rollup_not_summable")

    assert refusal.code == ToolErrorCode.ROLLUP_NOT_SUMMABLE
    assert "instead of the total" in refusal.fix["remedy"]
    assert 'stat_vars "separate"' in refusal.message


def test_an_unavailable_service_is_named_with_the_platforms_detail() -> None:
    refusal = _refusal("service_unavailable", detail="registry write pool exhausted")

    assert refusal.code == ToolErrorCode.SERVICE_UNAVAILABLE
    assert refusal.fix == {
        "service": "a dfo-apis dependency",
        "detail": "«registry write pool exhausted»",
    }
    assert "registry write pool exhausted" in refusal.message
    # Unset, which tells it from the `upstream_error` fallback.
    assert refusal.upstream_code is None


def test_a_problem_with_a_cause_still_refuses_under_its_own_code() -> None:
    refusal = _refusal("rate_coverage_gap", cause="currency_unmapped")

    assert (refusal.code, refusal.upstream_code) == ("upstream_error", "rate_coverage_gap")


def test_an_upstream_trace_id_is_logged_and_left_out_of_the_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    refusal = _refusal("too_many_rows", trace_id=trace_id)
    assert refusal.trace_id == trace_id

    with caplog.at_level(logging.WARNING, logger="data_mcp.refusals.refusal"):
        result = to_tool_result(refusal)

    [block] = result.content
    assert isinstance(block, TextContent)
    assert result.structured_content is not None
    assert "trace_id" not in result.structured_content
    assert trace_id not in json.dumps(result.structured_content) + block.text
    [record] = [r for r in caplog.records if r.name == "data_mcp.refusals.refusal"]
    assert trace_id in record.getMessage()
