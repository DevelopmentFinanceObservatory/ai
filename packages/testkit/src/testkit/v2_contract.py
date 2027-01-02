"""dfo-apis' `/v2` contract as the suites check against it, from `openapi.strict.json`. The
published `openapi.json` leaves a reply open to members and values it does not state, so a stale
double would pass it.

A JSON reply is checked whole. Any other body is checked by its status, media type and headers
alone, so the events of a `text/event-stream` reply are not checked. No dfo-ai client reads one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Container, Iterable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import httpx2
from jsonschema import Draft202012Validator, ValidationError
from jsonschema.protocols import Validator

from testkit.refusals import refuse

_CONTRACT_PATH = (
    Path(__file__).parents[4] / "services/data-mcp/tests/contract-v2/openapi.strict.json"
)


@cache
def contract() -> dict[str, Any]:
    return json.loads(_CONTRACT_PATH.read_text())


def problem_codes(*, in_answer: bool = False) -> dict[str, tuple[int, str]]:
    """The codes an answered question states under a 200 are left out unless `in_answer`."""
    return {
        code: (row["status"], row["action"])
        for code, row in contract()["x-problem-registry"].items()
        if isinstance(row, Mapping) and bool(row.get("in_answer")) is in_answer
    }


def route_codes(method: str, path: str) -> frozenset[str]:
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


def _told(error: ValidationError) -> str:
    """`error` with its place, read into the branch of a `oneOf` or `anyOf` the value comes closest
    to.
    """
    if error.validator not in ("oneOf", "anyOf") or not error.context:
        return f"{error.json_path}: {error.message}"
    branches: dict[object, list[ValidationError]] = {}
    for inner in error.context:
        branches.setdefault(inner.relative_schema_path[0], []).append(inner)
    closest = min(
        branches.values(),
        key=lambda broken: (any(inner.validator == "const" for inner in broken), len(broken)),
    )
    return "; ".join(_told(inner) for inner in closest)


def check_body(schema: str, body: object) -> None:
    errors = [_told(error) for error in _validator(schema).iter_errors(body)]
    assert errors == [], f"outside {schema}: {errors}"


# The reply headers dfo-ai reads. The contract also requires `Cache-Control` on every reply, which
# dfo-ai reads only from dfo-apis' version 1 routes, so a double may leave it out.
_READ_HEADERS = ("location", "retry-after", "etag", "vary")
_LOCATED = frozenset({302, 303, 307, 308})
# The statuses every route may answer with `Retry-After`, on a route that reaches them through its
# `default` response.
_RETRIED = frozenset({429, 500, 503})


@cache
def _templates() -> tuple[tuple[re.Pattern[str], str], ...]:
    """The most literal first, so `/v2/graph/node/detail` wins over a template that would read
    `detail` as a parameter.
    """
    paths = sorted(contract()["paths"], key=lambda path: (path.count("{"), -len(path)))
    return tuple(
        (re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$"), path) for path in paths
    )


def operation(method: str, path: str) -> tuple[str, dict[str, Any]]:
    for pattern, template in _templates():
        if pattern.match(path) and (found := contract()["paths"][template].get(method.lower())):
            return template, found
    raise AssertionError(f"the contract has no operation {method} {path}")


def _resolved(node: dict[str, Any], section: str) -> dict[str, Any]:
    if "$ref" not in node:
        return node
    return contract()["components"][section][node["$ref"].rsplit("/", 1)[-1]]


@cache
def _schema_validator(template: str, method: str, status: str, media: str) -> Validator:
    response = _resolved(contract()["paths"][template][method]["responses"][status], "responses")
    schema = response["content"][media]["schema"]
    return Draft202012Validator({**schema, "components": contract()["components"]})


def check_reply(method: str, path: str, reply: httpx2.Response) -> None:
    """Raises `AssertionError` when `reply` breaks the operation it answers, and records it, so a
    caller that catches it still fails its test. A HEAD is checked against the status and headers
    of GET, with no body.
    """
    if (refusal := reply_refusal(method, path, reply)) is not None:
        refuse(refusal)


def reply_refusal(
    method: str, path: str, reply: httpx2.Response, *, body_alone: bool = False
) -> str | None:
    """What `check_reply` refuses `reply` for, or `None`. With `body_alone`, `reply` stands for a
    parsed body, so the headers its status requires are not asked of it.
    """
    try:
        _hold(method, path, reply, body_alone=body_alone)
    except AssertionError as refused:
        return str(refused)
    return None


def _hold(method: str, path: str, reply: httpx2.Response, *, body_alone: bool) -> None:
    template, found = operation("GET" if method.upper() == "HEAD" else method, path)
    where = f"{method} {template} {reply.status_code}"
    responses = found["responses"]
    status = str(reply.status_code)
    if status not in responses:
        assert "default" in responses, f"{where}: a status the operation does not list"
        status = "default"
    response = _resolved(responses[status], "responses")
    if status == "default" and reply.status_code in _RETRIED:
        response = contract()["components"]["responses"]["ProblemRetry"]
    declared = {
        name.lower(): _resolved(header, "headers")
        for name, header in response.get("headers", {}).items()
    }
    missing = [
        name
        for name, header in declared.items()
        if not body_alone
        and name in _READ_HEADERS
        and name not in reply.headers
        and (header.get("required") or (name == "location" and reply.status_code in _LOCATED))
    ]
    assert missing == [], f"{where}: without the {missing} the status requires"
    for name in _READ_HEADERS:
        value = reply.headers.get(name)
        if name not in declared:
            assert value is None, f"{where}: a {name} header the status does not declare"
            continue
        if value is None:
            continue
        schema = declared[name]["schema"]
        typed: object = int(value) if schema.get("type") == "integer" and value.isdigit() else value
        errors = [error.message for error in Draft202012Validator(schema).iter_errors(typed)]
        assert errors == [], f"{where}: {name} {value!r}: {errors}"
    content = response.get("content", {})
    if not content or method.upper() == "HEAD":
        try:
            body = reply.content
        except httpx2.ResponseNotRead:
            return
        assert body == b"", f"{where}: a body the status does not declare"
        return
    media = reply.headers.get("content-type", "").split(";")[0].strip()
    assert media in content, f"{where}: media type {media!r}, the status lists {sorted(content)}"
    if not media.endswith("json"):
        return
    assert reply.content, f"{where}: no body, where the status declares one"
    try:
        body = json.loads(reply.content)
    except ValueError as malformed:
        raise AssertionError(f"{where}: a body that is not JSON: {malformed}") from malformed
    validator = _schema_validator(template, method.lower(), status, media)
    errors = [_told(error) for error in validator.iter_errors(body)]
    assert errors == [], f"{where}: {errors}"
    if reply.status_code >= 400 and isinstance(body, dict):
        assert body.get("status") == reply.status_code, (
            f"{where}: problem status {body.get('status')}"
        )
        codes = route_codes(method, template)
        assert body.get("code") in codes, f"{where}: code {body.get('code')!r} is not the route's"


def check_header(parameter: str, request: httpx2.Request) -> str:
    """The one value `request` sends for the contract's header `parameter`. Raises `AssertionError`
    when it is sent no times or twice, or breaks the schema.
    """
    stated = contract()["components"]["parameters"][parameter]
    values = request.headers.get_list(stated["name"])
    assert len(values) == 1, f"{stated['name']} sent {len(values)} times"
    Draft202012Validator(stated["schema"]).validate(values[0])
    return values[0]


RELEASE = "b" * 64


def search_answer(
    *parts: Mapping[str, Any], question: str = "dataset", release: str = RELEASE, **members: Any
) -> dict[str, Any]:
    """The answer's status is the one its parts share, `mixed` where they differ and `no_data` where
    it has none.
    """
    statuses = {str(part.get("status")) for part in parts} or {"no_data"}
    document = {
        "release": release,
        "question": question,
        "status": statuses.pop() if len(statuses) == 1 else "mixed",
        "as_of": "2026-12-15",
        "parts": [dict(part) for part in parts],
        **members,
    }
    check_reply("POST", "/v2/search/resolve", httpx2.Response(200, json=document))
    return document


def service_document(**members: Any) -> dict[str, Any]:
    document = {
        "stability": "preview",
        "formats": ["csv", "parquet"],
        "caps": {},
        "limits": {"answer_parts": 8, "series_page": 200, "scope_option_id": "opaque"},
        "deprecations": [],
        **members,
    }
    check_body("ServiceDocument", document)
    return document


_EXPIRES = {"retention": "temporary", "expires_at": "2027-01-15T00:00:00Z"}


def as_input(
    *keys: str,
    single: Iterable[str] = (),
    summed: Iterable[str] = (),
    unstated: Iterable[str] = (),
    one_member: Container[str] = (),
    **members: Any,
) -> dict[str, Any]:
    """`one_member` are the keys that have one member."""
    states = {"key": keys, "single": single, "summed": summed, "unstated": unstated}
    columns = [
        {"name": name, "state": state, **({"one_member": True} if name in one_member else {})}
        for state, names in states.items()
        for name in names
    ]
    return {
        "columns": sorted(columns, key=lambda column: column["name"]),
        "kind": "points",
        "spans": False,
        "one_period": False,
        "values": "figures",
        "depth": 0,
        **members,
    }


_PARTIES = ("provider", "recipient")
ADDITIVE = ("crsPurpose", "financeType", "flowType")


def base_as_input(definition: Mapping[str, Any], *, places: bool = True) -> dict[str, Any]:
    """The `as_input` dfo-apis states for the base `definition`. One that names no role has every
    place, unless its measure has no `places`.
    """
    slots = (definition.get("shape") or {}).get("slots") or {}
    several = {
        name: isinstance(held, Mapping) and len(held.get("set") or ()) > 1
        for name, held in slots.items()
    }
    roles = {
        name: isinstance(held, list) and len(held) > 1
        for name, held in (definition.get("roles") or {}).items()
    } | dict.fromkeys(definition.get("open_roles") or (), True)
    keys = [name for name, many in (several | roles).items() if many]
    window = definition.get("window") or {}
    start, end = window.get("from"), window.get("to")
    flow = not roles.keys().isdisjoint(_PARTIES) or not (roles or places)
    return as_input(
        *keys,
        *(["place"] if places and not roles else []),
        single=[name for name, many in roles.items() if not many],
        summed=[
            name
            for name in ADDITIVE
            if name not in keys and (name not in slots or slots[name] is not None)
        ],
        unstated=[name for name in _PARTIES if flow and name not in roles],
        one_period=window.get("kind") == "latest" or (start is not None and start == end),
    )


def dataset(dataset_id: str, **members: Any) -> dict[str, Any]:
    definition = members.get("definition")
    stated = definition is not None and "steps" not in definition
    document = {
        "id": dataset_id,
        "kind": "base",
        **({"as_input": base_as_input(definition)} if stated else {}),
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{dataset_id}/versions"},
        **members,
    }
    check_body("Dataset", document)
    return document


def dataset_created(dataset_id: str, **members: Any) -> httpx2.Response:
    return httpx2.Response(
        201,
        json=dataset(dataset_id, **members),
        headers={"location": f"/v2/datasets/{dataset_id}"},
    )


JOB_ID = "job_" + "0" * 26


def job(status: str, *, done: bool = False, **members: Any) -> dict[str, Any]:
    dataset_id = "spec_" + "1" * 32
    document = {
        "id": JOB_ID,
        "kind": "build",
        "status": status,
        "done": done,
        "dataset": {"id": dataset_id, "href": f"/v2/datasets/{dataset_id}"},
        "progress": {"rows_written": 0, "rows_estimated": None},
        "created_at": "2026-12-15T00:00:00Z",
        **members,
    }
    check_body("Job", document)
    return document


def component(
    component_id: str,
    *,
    kind: str,
    revision: int = 1,
    schema: str = "Component",
    **members: Any,
) -> dict[str, Any]:
    created_at = "2026-12-15T00:00:00Z"
    document = {
        "id": component_id,
        "kind": kind,
        "revision": revision,
        "revisions": [{"revision": n, "created_at": created_at} for n in range(1, revision + 1)],
        "published": False,
        "listed": False,
        "created_at": created_at,
        **members,
    }
    check_body(schema, document)
    return document


def version_facts(dataset_id: str, version_id: str, **members: Any) -> dict[str, Any]:
    facts = {
        "id": version_id,
        "dataset": {"id": dataset_id, "href": f"/v2/datasets/{dataset_id}"},
        **({} if "retention" in members else _EXPIRES),
        "built_at": "2026-12-15T00:00:00Z",
        "cite_as": f"https://data.example/v/{version_id}",
        "rows_sha256": "0" * 64,
        "coverage": {"places": 1, "from": 2023, "to": 2023, "series": 1, "rows": 1},
        "series": [],
        "series_total": 1,
        "files": {},
        **members,
    }
    check_body("VersionFacts", facts)
    return facts


def problem(code: str, **members: Any) -> dict[str, Any]:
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
    """The contract requires `Retry-After` of a 429, a 500 and a 503."""
    document = problem(code, **members)
    sent = httpx2.Headers({"content-type": "application/problem+json"})
    if document["status"] in _RETRIED:
        sent["retry-after"] = str(document.get("retry_after", 1))
    sent.update(headers or {})
    return httpx2.Response(document["status"], content=json.dumps(document).encode(), headers=sent)
