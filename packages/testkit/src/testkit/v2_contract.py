"""dfo-apis' `/v2` contract as the suites check against it: the copied `openapi.json`
data-mcp's tests keep.

`problem` builds a refusal from the contract's problem registry (`x-problem-registry`), so
a fake states the status and action dfo-apis does and no member the contract lacks.
`check_body` holds a posted body to a component schema, and `check_header` a request's
header to its parameter's.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import httpx2
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

_CONTRACT_PATH = Path(__file__).parents[4] / "services/data-mcp/tests/contract-v2/openapi.json"


@cache
def contract() -> dict[str, Any]:
    return json.loads(_CONTRACT_PATH.read_text())


def problem_codes(*, in_answer: bool = False) -> dict[str, tuple[int, str]]:
    """Each code of the registry a refused call states, with its status and action. The codes
    an answered question states under a 200 are left out unless `in_answer`."""
    return {
        code: (row["status"], row["action"])
        for code, row in contract()["x-problem-registry"].items()
        if isinstance(row, Mapping) and bool(row.get("in_answer")) is in_answer
    }


def route_codes(method: str, path: str) -> frozenset[str]:
    """The problem codes the contract lists on `method path`, with those any route raises."""
    return frozenset(
        {
            *contract()["paths"][path][method.lower()]["x-problem-codes"],
            *contract()["x-common-problem-codes"]["codes"],
        }
    )


@cache
def _validator(schema: str) -> Validator:
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{schema}", "components": contract()["components"]}
    )


def check_body(schema: str, body: object) -> None:
    """Hold `body` to the contract's component `schema`.

    Raises:
        AssertionError: `body` breaks the schema, naming each place.
    """
    errors = [
        f"{error.json_path}: {error.message}" for error in _validator(schema).iter_errors(body)
    ]
    assert errors == [], f"outside {schema}: {errors}"


def check_header(parameter: str, request: httpx2.Request) -> str:
    """The one value `request` sends for the contract's header `parameter`, held to its
    schema.

    Raises:
        AssertionError: `request` sends the header no times or twice, or its value breaks
            the schema.
    """
    stated = contract()["components"]["parameters"][parameter]
    values = request.headers.get_list(stated["name"])
    assert len(values) == 1, f"{stated['name']} sent {len(values)} times"
    Draft202012Validator(stated["schema"]).validate(values[0])
    return values[0]


def problem(code: str, **members: Any) -> dict[str, Any]:
    """The problem document dfo-apis answers for `code`, with `members` beside the status and
    action its registry row states, held to the contract's `Problem`."""
    status, action = problem_codes()[code]
    document = {
        "type": "about:blank",
        "title": code.replace("_", " ").capitalize(),
        "status": status,
        "detail": f"The request was refused: {code}.",
        "code": code,
        "action": action,
        **members,
    }
    check_body("Problem", document)
    return document


def problem_response(
    code: str, *, headers: Mapping[str, str] | None = None, **members: Any
) -> httpx2.Response:
    """`problem(code, **members)` as the response dfo-apis sends."""
    document = problem(code, **members)
    return httpx2.Response(
        document["status"],
        content=json.dumps(document).encode(),
        headers={"content-type": "application/problem+json", **(headers or {})},
    )
