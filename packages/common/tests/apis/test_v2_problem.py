"""Reading a dfo-apis `/v2` problem (`common.apis.v2_problem`)."""

from __future__ import annotations

import json

import pytest
from common.apis.v2_problem import read_v2_problem
from testkit.v2_contract import problem, problem_codes


@pytest.mark.parametrize("code", sorted(problem_codes()))
def test_every_registry_problem_is_read_with_its_code_and_action(code: str) -> None:
    status, action = problem_codes()[code]
    next_calls = [{"tool": "get_data", "method": "GET", "href": "/v2/datasets"}]
    document = problem(code, detail="What happened.", pointer="/select", next=next_calls)

    read = read_v2_problem(json.dumps(document).encode(), status=status, retry_after=None)

    assert read is not None
    assert (read.code, read.action, read.status) == (code, action, status)
    assert (read.detail, read.pointer) == ("What happened.", "/select")
    assert list(read.next) == next_calls
    assert read.retryable is (action == "retry")


@pytest.mark.parametrize(
    ("stated", "header", "waits"),
    [(7, None, 7), (None, "9", 9), (7, "9", 7), (None, None, None)],
    ids=["body", "header", "both", "neither"],
)
def test_the_wait_is_the_problems_then_the_headers(
    stated: int | None, header: str | None, waits: float | None
) -> None:
    members = {} if stated is None else {"retry_after": stated}
    document = problem("rate_limited", **members)

    read = read_v2_problem(json.dumps(document).encode(), status=429, retry_after=header)

    assert read is not None
    assert read.retry_after_s == waits


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"<html>",
        b"[]",
        b'{"code": "not_found", "detail": "d", "retryable": false}',
        b'{"code": "not_found", "action": "wait"}',
        b'{"action": "stop"}',
    ],
    ids=["empty", "html", "list", "earlier-contract", "unknown-action", "no-code"],
)
def test_a_body_that_is_no_v2_problem_is_left_to_the_caller(body: bytes) -> None:
    assert read_v2_problem(body, status=404, retry_after=None) is None
