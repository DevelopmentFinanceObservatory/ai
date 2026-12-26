"""The derive client over dfo-apis' recorded answers (`testkit.derives`), sent through
`LiveApisClient` as a service with no client of its own sends them."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.derive import (
    BuildTimedOut,
    DerivedVersion,
    InputVersion,
    RowsOverCeiling,
    build_derived,
    derivation_of,
    derived_rows,
)
from common.apis.errors import ApisCallError
from common.apis.versions import (
    ROWS_ROUTE,
    AnswerUnusable,
    BuildFailed,
    StillBuilding,
    api_path,
    fetch_file,
)
from common.service.call_limit import CallDeadline
from common.service.caller import supplied_caller
from common.service.row_budget import row_budget
from testkit.derives import APIS, RecordedDerives, Recording, recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import job, problem, problem_response, version_facts

_VERSIONS = "/v2/datasets/{id}/versions"
_JOB = "/v2/jobs/{id}"


@pytest.fixture
def apis() -> RecordedDerives:
    return RecordedDerives()


@pytest.fixture
async def client(apis: RecordedDerives) -> AsyncGenerator[LiveApisClient]:
    async with LiveApisClient(
        # A backoff longer than the wait a 503 states, so a call that may repeat does.
        base_url=APIS,
        transport=apis.transport,
        caller_principal="vouched",
        backoff_base_s=2.0,
    ) as live:
        yield live


async def _build(
    client: LiveApisClient, held: Recording, *, seconds: float = 30.0, **moved: str
) -> DerivedVersion:
    return await build_derived(
        client,
        held.derive,
        read={**held.read, **moved},
        deadline=CallDeadline.after(seconds),
    )


@pytest.mark.parametrize(
    ("name", "keys", "unit"),
    [
        ("sum", ("financingRecipient",), "CurrencyUSD"),
        ("sum_of_datasets", ("financingRecipient",), "CurrencyUSD"),
        ("breakdown", ("financingRecipient", "stat_var_crsPurpose"), "CurrencyUSD"),
        ("growth", ("financingRecipient",), "RelativeChange"),
        ("share", ("financingProvider",), "Percent"),
        ("rank", ("financingProvider",), "CurrencyUSD"),
        ("rolling", ("financingProvider",), "CurrencyUSD"),
        ("comparison", ("financingProvider",), "CurrencyUSD"),
        ("queued", ("financingRecipient",), "CurrencyUSD"),
    ],
)
async def test_each_calculation_is_built_and_its_rows_read(
    apis: RecordedDerives,
    client: LiveApisClient,
    name: str,
    keys: tuple[str, ...],
    unit: str,
) -> None:
    held = recording(name)

    version = await _build(client, held)
    rows = version.facts["coverage"]["rows"]
    async with derived_rows(
        client,
        version,
        max_rows=rows,
        deadline=CallDeadline.after(30.0),
        storage=apis.storage,
    ) as read:
        assert (read.frame.num_rows, read.keys, read.unit) == (rows, keys, unit)
        assert set(keys) < set(read.columns)
        assert row_budget().in_flight == rows

    assert row_budget().in_flight == 0
    assert (version.dataset_id, version.version_id) == (held.dataset_id, held.version_id)
    assert version.inputs == tuple(
        InputVersion(name=each, dataset_id=bound, built=held.read[each], read=held.read[each])
        for each, bound in held.derive["inputs"].items()
    )
    assert version.moved == ()
    followed = [f"GET {_JOB}", f"GET {_VERSIONS}/{{cv}}"] if name == "queued" else []
    assert apis.routes() == [
        "POST /v2/datasets",
        f"POST {_VERSIONS}",
        *followed,
        f"GET {_VERSIONS}/{{cv}}/data",
    ]


_OLD, _KEPT = "cv_" + "0" * 32, "cv_" + "1" * 32


@pytest.mark.parametrize("answer", ["held", "withdrawn", "kept"])
async def test_an_input_built_at_another_version_than_was_read_is_named(
    apis: RecordedDerives, client: LiveApisClient, answer: str
) -> None:
    held = recording("sum_of_datasets")
    debt = held.derive["inputs"]["debt"]
    replies = {
        "held": [httpx2.Response(200, json=version_facts(debt, _OLD))],
        "withdrawn": [problem_response("version_withdrawn")],
        "kept": [_redirect(debt, _KEPT), httpx2.Response(200, json=version_facts(debt, _KEPT))],
    }
    apis.answer_next("GET", f"{_VERSIONS}/{{cv}}", *replies[answer])

    version = await _build(client, held, debt=_OLD)

    [moved] = version.moved
    read = _KEPT if answer == "kept" else _OLD
    assert (moved.name, moved.read, moved.built) == ("debt", read, held.read["debt"])


async def test_a_version_1_id_of_the_built_version_is_no_move(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    held = recording("sum_of_datasets")
    debt, built = held.derive["inputs"]["debt"], held.read["debt"]
    facts = httpx2.Response(200, json=version_facts(debt, built))
    apis.answer_next("GET", f"{_VERSIONS}/{{cv}}", _redirect(debt, built), facts)

    version = await _build(client, held, debt=_OLD)

    assert version.moved == ()
    assert {each.name: each.read for each in version.inputs} == held.read


def _redirect(dataset_id: str, cv: str) -> httpx2.Response:
    """Route 10's answer to a version 1 id: the version kept under a new one."""
    return httpx2.Response(308, headers={"Location": f"/v2/datasets/{dataset_id}/versions/{cv}"})


async def test_the_facts_a_reader_is_told_are_typed(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    held = recording("growth")
    facts = held.exchanges[1]["reply"]["body"]
    member = {"id": "country/XKX", "label": "Kosovo"}
    warning = {
        "code": "members_left_out",
        "severity": "warn",
        "detail": "One total was left out.",
        "params": {"kind": "total", "step": "total", "rows": 1, "members": [member]},
    }
    # The pinned contract states no `frame` file.
    files = {name: each for name, each in facts["files"].items() if name != "frame"}
    location = held.exchanges[1]["reply"]["headers"]["location"]
    lacking = {"input": "aid", "label": "country/GRC, country/GHA"}
    periods = facts["resolved_periods"] | {"left_out": [lacking]}
    apis.answer_next(
        "POST",
        _VERSIONS,
        httpx2.Response(
            201,
            json={**facts, "files": files, "warnings": [warning], "resolved_periods": periods},
            headers={"location": location},
        ),
    )

    version = await _build(client, held)

    [left_out] = version.members_left_out
    assert (left_out.kind, left_out.step) == ("total", "total")
    assert [(each.id, each.label) for each in left_out.members] == [("country/XKX", "Kosovo")]
    assert [each.code for each in version.warnings] == ["members_left_out"]
    assert version.resolved_periods is not None
    assert (version.resolved_periods.period, version.resolved_periods.rule) == ("2022", "half1")
    assert version.resolved_periods.left_out == (("aid", "country/GRC, country/GHA"),)


@pytest.mark.parametrize("fault", ["another_dataset", "no_inputs"])
async def test_a_version_that_is_not_the_calculations_is_refused(
    apis: RecordedDerives, client: LiveApisClient, fault: str
) -> None:
    held = recording("sum")
    assert held.dataset_id is not None
    inputs = {} if fault == "no_inputs" else {"inputs": dict(held.read)}
    dataset_id = held.dataset_id if fault == "no_inputs" else "spec_" + "0" * 32
    version_id = "cv_" + "0" * 32
    facts = version_facts(dataset_id, version_id, **inputs)
    location = f"/v2/datasets/{dataset_id}/versions/{version_id}"
    apis.answer_next(
        "POST",
        _VERSIONS,
        httpx2.Response(201, json=facts, headers={"location": location}),
    )

    with pytest.raises(AnswerUnusable):
        await _build(client, held)


async def test_a_refused_step_keeps_its_code_cause_and_pointer(client: LiveApisClient) -> None:
    with pytest.raises(ApisCallError) as refused:
        await _build(client, recording("refused_step"))

    stated = refused.value.problem
    assert stated is not None
    assert (stated.status, stated.code) == (422, "derive_step_invalid")
    assert (stated.cause, stated.pointer) == ("role_ambiguous", "/derive/steps/0/by")


@pytest.mark.parametrize(
    ("route", "code", "members"),
    [
        ("/v2/datasets", "version_withdrawn", {"pointer": "/derive/inputs/aid"}),
        (_VERSIONS, "rate_limited", {"retry_after": 7}),
        (_VERSIONS, "service_unavailable", {"cause": "build_interrupted", "retry_after": 1}),
    ],
)
async def test_a_refused_request_is_sent_once_and_keeps_its_problem(
    apis: RecordedDerives, client: LiveApisClient, route: str, code: str, members: dict[str, Any]
) -> None:
    apis.answer_next("POST", route, problem_response(code, **members))

    with pytest.raises(ApisCallError) as refused:
        await _build(client, recording("sum"))

    stated = refused.value.problem
    assert stated is not None
    assert (stated.code, stated.cause) == (code, members.get("cause"))
    assert stated.pointer == members.get("pointer")
    assert stated.retry_after_s == members.get("retry_after")
    assert apis.routes().count(f"POST {route}") == 1


async def test_a_failed_job_keeps_its_problem(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    stated = problem("derive_step_invalid", cause="coverage_insufficient", pointer="/steps/0")
    apis.answer_next(
        "GET", _JOB, httpx2.Response(200, json=job("failed", done=True, problem=stated))
    )

    with pytest.raises(BuildFailed) as failed:
        await _build(client, recording("queued"))

    held = failed.value.problem
    assert (held.code, held.cause) == ("derive_step_invalid", "coverage_insufficient")
    assert held.pointer == "/steps/0"


async def test_a_job_that_outlasts_the_deadline_is_named_for_the_next_call(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    apis.answer_next("GET", _JOB, problem_response("rate_limited", retry_after=60))

    with pytest.raises(StillBuilding) as building:
        await _build(client, recording("queued"))

    accepted = recording("queued").exchanges[1]["reply"]["body"]
    assert building.value.job_id == accepted["id"]
    assert (building.value.last_error, building.value.retry_after_s) == ("rate_limited", 60.0)


@pytest.mark.parametrize("end", ["deadline", "cancelled"])
async def test_an_unanswered_build_ends_with_its_call_and_leaves_no_task(end: str) -> None:
    asked = asyncio.Event()
    held = recording("sum")

    async def silent(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/datasets":
            return httpx2.Response(200, json=held.exchanges[0]["reply"]["body"])
        asked.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    before = asyncio.all_tasks()
    async with LiveApisClient(base_url=APIS, transport=StubTransport(silent, apis=APIS)) as client:
        call = asyncio.create_task(_build(client, held, seconds=2.2 if end == "deadline" else 30.0))
        await asked.wait()
        if end == "cancelled":
            call.cancel()
        expected = asyncio.CancelledError if end == "cancelled" else BuildTimedOut
        async with asyncio.timeout(5.0):
            with pytest.raises(expected):
                await call

    assert asyncio.all_tasks() == before


@pytest.mark.parametrize(("passed_s", "raised"), [(30.0, BuildTimedOut), (0.0, ApisCallError)])
async def test_a_call_that_ends_unanswered_names_the_deadline_only_where_it_passed(
    passed_s: float, raised: type[Exception]
) -> None:
    now = [0.0]

    def unanswered(request: httpx2.Request) -> httpx2.Response:
        now[0] += passed_s
        raise httpx2.ReadTimeout("no answer", request=request)

    async with LiveApisClient(
        base_url=APIS, transport=StubTransport(unanswered, apis=APIS)
    ) as client:
        with pytest.raises(raised):
            await build_derived(
                client,
                recording("sum").derive,
                read={},
                deadline=CallDeadline.after(20.0, clock=lambda: now[0]),
            )


async def test_too_short_a_call_asks_for_no_build(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    """dfo-apis answers `Prefer: wait=0` from an anonymous caller with a 401."""
    with pytest.raises(BuildTimedOut):
        await _build(client, recording("sum"), seconds=1.5)

    assert apis.routes() == ["POST /v2/datasets"]


async def test_the_caller_is_named_to_dfo_apis(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    caller = "ip:" + "a" * 32
    with supplied_caller(caller):
        await _build(client, recording("queued"))

    assert {call.headers.get("x-dfo-caller") for call in apis.calls} == {caller}
    assert {call.headers.get("x-dfo-caller-principal") for call in apis.calls} == {"vouched"}


async def test_a_malformed_fixed_input_is_refused_before_any_request(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    held = recording("sum")
    fixed = {"dataset": held.derive["inputs"]["aid"]}
    derive = {**held.derive, "inputs": {"aid": fixed}}

    with pytest.raises(ValueError, match="aid"):
        await build_derived(client, derive, read={}, deadline=CallDeadline.after(30.0))

    assert apis.calls == []


async def test_rows_past_the_ceiling_are_refused_before_their_file_is_asked_for(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    version = await _build(client, recording("sum"))
    built = len(apis.calls)

    with pytest.raises(RowsOverCeiling):
        async with derived_rows(
            client,
            version,
            max_rows=9,
            deadline=CallDeadline.after(30.0),
            storage=apis.storage,
        ):
            pass

    assert len(apis.calls) == built


async def test_a_file_that_is_not_the_versions_is_refused(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    version = await _build(client, recording("sum"))
    other = httpx2.MockTransport(lambda _: httpx2.Response(200, content=b"other rows"))

    with pytest.raises(AnswerUnusable, match="sha256"):
        async with derived_rows(
            client, version, max_rows=10, deadline=CallDeadline.after(30.0), storage=other
        ):
            pass


async def test_a_body_no_recording_holds_fails_by_name(client: LiveApisClient) -> None:
    held = recording("sum")
    steps = [{**held.derive["steps"][0], "by": "provider"}]

    with pytest.raises(AssertionError, match="no recording of POST /v2/datasets"):
        await build_derived(
            client,
            {**held.derive, "steps": steps},
            read={},
            deadline=CallDeadline.after(30.0),
        )


def test_a_calculations_frame_keeps_the_date_of_the_data_under_it() -> None:
    made = {"inputs": {"in0": "cv_" + "1" * 32}, "data_built_at": "2026-11-02T00:00:00Z"}

    assert derivation_of({**made, "built_at": "2026-12-25T00:00:00Z", "warnings": []}) == made
    assert derivation_of({"data_built_at": made["data_built_at"]}) is None


async def test_a_certified_input_is_sent_and_built_at_its_exact_version(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    held = recording("sum")
    fixed = {"dataset": held.derive["inputs"]["aid"], "version": _OLD}
    derive = {**held.derive, "inputs": {"aid": fixed}}
    reply = held.exchanges[0]["reply"]
    body = reply["body"]
    body = {**body, "definition": {**body["definition"], "inputs": {"aid": fixed}}}
    apis.answer_next(
        "POST",
        "/v2/datasets",
        httpx2.Response(reply["status"], headers=reply["headers"], json=body),
    )

    built_reply = held.exchanges[1]["reply"]
    built_facts = {**built_reply["body"], "inputs": {"aid": _OLD}}
    apis.answer_next(
        "POST",
        _VERSIONS,
        httpx2.Response(built_reply["status"], headers=built_reply["headers"], json=built_facts),
    )

    version = await build_derived(
        client, derive, read={"aid": fixed["version"]}, deadline=CallDeadline.after(30)
    )

    posted = next(request for request in apis.calls if request.method == "POST")
    assert json.loads(posted.content)["derive"]["inputs"] == {"aid": fixed}
    assert version.inputs[0].built == fixed["version"]


@pytest.mark.parametrize("mismatch", ["definition", "built-version"])
async def test_a_fixed_input_that_was_not_preserved_refuses(
    apis: RecordedDerives, client: LiveApisClient, mismatch: str
) -> None:
    held = recording("sum")
    fixed = {"dataset": held.derive["inputs"]["aid"], "version": held.read["aid"]}
    derive = {**held.derive, "inputs": {"aid": fixed}}
    reply = held.exchanges[0]["reply"]
    original = reply["body"]
    stated = fixed if mismatch == "built-version" else fixed["dataset"]
    body = {**original, "definition": {**original["definition"], "inputs": {"aid": stated}}}
    apis.answer_next(
        "POST",
        "/v2/datasets",
        httpx2.Response(reply["status"], headers=reply["headers"], json=body),
    )
    if mismatch == "built-version":
        result = held.exchanges[1]["reply"]
        facts = {**result["body"], "inputs": {"aid": "cv_" + "f" * 32}}
        apis.answer_next(
            "POST",
            _VERSIONS,
            httpx2.Response(result["status"], headers=result["headers"], json=facts),
        )
    with pytest.raises(AnswerUnusable):
        await build_derived(
            client, derive, read={"aid": fixed["version"]}, deadline=CallDeadline.after(30)
        )


async def test_a_latest_input_must_not_be_silently_fixed(
    apis: RecordedDerives, client: LiveApisClient
) -> None:
    held = recording("sum")
    fixed = {"dataset": held.derive["inputs"]["aid"], "version": held.read["aid"]}
    reply = held.exchanges[0]["reply"]
    original = reply["body"]
    body = {**original, "definition": {**original["definition"], "inputs": {"aid": fixed}}}
    apis.answer_next(
        "POST",
        "/v2/datasets",
        httpx2.Response(reply["status"], headers=reply["headers"], json=body),
    )
    with pytest.raises(AnswerUnusable):
        await _build(client, held)


@pytest.mark.parametrize(
    "link", ["/api/skills", "/v2/datasets/../other", "/v2/datasets/%2E%2E/other"]
)
def test_dataset_links_cannot_leave_the_v2_dataset_namespace(link: str) -> None:
    with pytest.raises(AnswerUnusable):
        api_path(link, what="dataset version")


async def test_a_version_file_redirect_cannot_request_a_legacy_api_path() -> None:
    source = recording("sources")
    dataset, version = next(iter(source.read.items()))
    link = f"{ROWS_ROUTE.format(id=dataset, cv=version)}?format=frame"
    storage_calls: list[httpx2.Request] = []

    def storage(request: httpx2.Request) -> httpx2.Response:
        storage_calls.append(request)
        return httpx2.Response(200, content=b"not a storage file")

    def reply(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(302, headers={"Location": f"{APIS}/api/skills"})

    async with LiveApisClient(base_url=APIS, transport=StubTransport(reply, apis=APIS)) as live:
        with pytest.raises(AnswerUnusable):
            await fetch_file(
                live, link, deadline=CallDeadline.after(5), storage=httpx2.MockTransport(storage)
            )

    assert storage_calls == []
