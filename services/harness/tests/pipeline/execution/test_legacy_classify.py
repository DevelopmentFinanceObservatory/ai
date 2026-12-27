"""Coverage that exercises the rollback readers."""

from __future__ import annotations

import httpx2
import pytest
from analysis_mcp.errors.refusal import to_tool_result
from analysis_mcp.runner.legacy.client import RUNNER_CODES, refusal_for
from harness.pipeline.execution.classify import (
    Disposition,
    classify_refusal,
    parse_tool_failure,
)
from harness.pipeline.surface.tool_surface import ToolCallResult
from mcp.types import TextContent

from .test_classify import _PLACED, AnalysisCode, DataCode


def runner_problem(
    *, status: int, code: str, title: str, retryable: bool = True, retry_after: int | None = None
) -> httpx2.Response:
    """A refusal as dfo-apis' analysis route renders one its own handling does not
    name (`datasets_api.doors.analysis._refused`, through `Envelope.render`): the
    problem document with `retryable` and no `retry_mode` or `fix`, and a
    `Retry-After` of `retry_after` seconds when given."""
    body = {
        "type": f"/codes/{code}",
        "title": title,
        "status": status,
        "detail": f"{title}: the run could not finish.",
        "code": code,
        "trace_id": "0af7651916cd43dd8448eb211c80319c",
        "capability_version": "cap_2026_11",
        "retryable": retryable,
    }
    return httpx2.Response(
        status,
        json=body,
        headers={
            "content-type": "application/problem+json",
            "cache-control": "no-store",
            **({} if retry_after is None else {"retry-after": str(retry_after)}),
        },
    )


async def runner_refused(
    *, status: int, code: str, title: str, retryable: bool = True, retry_after: int | None = None
) -> ToolCallResult:
    """The result an analysis-mcp tool returns for `runner_problem`'s refusal."""
    served = to_tool_result(
        await refusal_for(
            runner_problem(
                status=status,
                code=code,
                title=title,
                retryable=retryable,
                retry_after=retry_after,
            ),
            refs_by_root={},
        )
    )
    text = "".join(part.text for part in served.content if isinstance(part, TextContent))
    return ToolCallResult(is_error=True, structured_content=served.structured_content, text=text)


@pytest.mark.parametrize(
    ("status", "code", "title", "retryable", "decision"),
    [
        (
            503,
            "upstream_version_changed",
            "Upstream Version Changed",
            True,
            Disposition.REDISCOVER,
        ),
        # dfo-apis marks it retryable when a second member walk can settle members the
        # first left unsettled; the stated mode outranks the code's stop bucket.
        (422, "member_not_resolvable", "Member Not Resolvable", True, Disposition.RETRY_LATER),
        (422, "member_not_resolvable", "Member Not Resolvable", False, Disposition.STOP),
        (504, "timeout", "Gateway Timeout", True, Disposition.RETRY_LATER),
    ],
    ids=[
        "upstream-version-changed",
        "member-not-resolvable-unsettled",
        "member-not-resolvable",
        "timeout",
    ],
)
async def test_a_runner_refusal_reaches_the_executors_decision_for_its_code(
    status: int, code: str, title: str, retryable: bool, decision: Disposition
) -> None:
    """A runner refusal's `retryable` decides its mode only where its code carries
    no fixed one, and the refusal analysis-mcp returns reaches that decision."""
    refused = await runner_refused(status=status, code=code, title=title, retryable=retryable)
    payload = refused.structured_content
    assert payload is not None

    assert classify_refusal(parse_tool_failure(payload)) is decision


def test_every_code_either_server_can_answer_with_is_placed_exactly_once() -> None:
    # A new server code must be placed here deliberately, not fall into the
    # stop bucket by omission: this fails until someone picks a side.
    served = (
        {code.value for code in DataCode} | {code.value for code in AnalysisCode} | RUNNER_CODES
    )
    placed = frozenset().union(*_PLACED)

    assert served == placed, {
        "unplaced": sorted(served - placed),
        "stale": sorted(placed - served),
    }
    assert sum(len(codes) for codes in _PLACED) == len(placed), "a code sits in two sets"
