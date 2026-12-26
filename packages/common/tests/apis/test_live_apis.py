"""`common.apis.client`: each route's request and its parsing of answers and refusals."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError, AuthProvider
from common.apis.client import (
    PRINCIPAL_HEADER,
    SPEC_NOT_FOUND,
    LiveApisClient,
)
from common.apis.edit import DatasetEdit
from common.apis.errors import (
    RESPONSE_INVALID,
    ROUTE_GROUP_ABSENT,
    WITHDRAWAL_CHECK_FAILED,
    ApisRouteGroupAbsent,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
)
from common.apis.models import (
    Current,
    FramePair,
    Moved,
    Pending,
    PlaceListing,
    StatedScopeEntry,
    StatedScopeReading,
)
from common.service.call_limit import CallDeadline, use_call_deadline
from testkit import v2_contract
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

DATASETS_PRINCIPAL = "datasets-principal-7f3a"
LIVE_PRINCIPAL = "live-principal-91bc"
SPEC = "spec_" + "c" * 32
CV = "cv_" + "d" * 16
FRAME = FramePair(spec_id=SPEC, content_version=CV)

Handler = Callable[[httpx2.Request], httpx2.Response]
# Why a test serves a body the contract refuses: the client must refuse it too.
_REFUSED_BODY = "a body outside the contract, which the client refuses"


class Calls:
    """The requests a handler saw, and an optional answer per request."""

    def __init__(self, *answers: httpx2.Response | Exception) -> None:
        self.requests: list[httpx2.Request] = []
        self._answers = list(answers)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        answer = self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_client(
    handler: Handler,
    *,
    datasets_principal: str | None = DATASETS_PRINCIPAL,
    live_refresh_principal: str | None = LIVE_PRINCIPAL,
    auth: AuthProvider | None = None,
    max_attempts: int = 1,
    slept: list[float] | None = None,
) -> LiveApisClient:
    async def sleep(seconds: float) -> None:
        if slept is not None:
            slept.append(seconds)

    return LiveApisClient(
        base_url="http://apis.test",
        datasets_principal=datasets_principal,
        live_refresh_principal=live_refresh_principal,
        auth=auth,
        transport=StubTransport(handler, apis="http://apis.test"),
        max_attempts=max_attempts,
        read_timeout_s=50.0,
        sleep=sleep,
    )


class CountingAuth:
    """An auth hook that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> Mapping[str, str]:
        self.calls += 1
        return {TOKEN_HEADER: f"Bearer token-{self.calls}"}


def ok(body: object, status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=body)


def problem(
    status: int, code: str, *, constraint_id: str | None = None, retryable: bool = False
) -> httpx2.Response:
    body: dict[str, Any] = {"code": code, "retryable": retryable, "detail": "refused"}
    if constraint_id is not None:
        body["constraint_id"] = constraint_id
    return httpx2.Response(status, json=body, headers={"content-type": "application/problem+json"})


async def _refresh(client: LiveApisClient) -> None:
    await client.refresh_frame(spec_id=SPEC, content_version=CV)


def body_of(request: httpx2.Request) -> Any:
    return json.loads(request.content)


# read_version_definition

# A dataset version's manifest as dfo-apis served it, the `definition` of which is the
# `VersionDefinition` answer's own.
VERSION_MANIFEST: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dfo_apis_definition_manifest.json").read_text()
)
# `GET /api/datasets/{spec_id}/{content_version}/definition`'s answer for that version.
VERSION_DEFINITION: dict[str, Any] = {
    "schema_version": 1,
    "spec_id": VERSION_MANIFEST["definition"]["spec_id"],
    "content_version": VERSION_MANIFEST["content_version"],
    "definition": VERSION_MANIFEST["definition"],
}


async def test_read_version_definition_returns_the_manifests_definition_with_no_credential() -> (
    None
):
    spec_id = VERSION_MANIFEST["definition"]["spec_id"]
    content_version = VERSION_MANIFEST["content_version"]
    calls = Calls(ok(VERSION_DEFINITION))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        definition = await client.read_version_definition(
            spec_id=spec_id, content_version=content_version
        )

    (request,) = calls.requests
    assert (request.method, request.url.path) == (
        "GET",
        f"/api/datasets/{spec_id}/{content_version}/definition",
    )
    assert PRINCIPAL_HEADER not in request.headers
    assert definition == VERSION_MANIFEST["definition"]
    assert definition["identity"]["requested_window"] == {"kind": "latest"}


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "snapshot_not_found"),
        (404, SPEC_NOT_FOUND),
        (410, "snapshot_revoked"),
        (410, "artifact_expired"),
    ],
)
async def test_read_version_definition_raises_a_version_apis_does_not_hold(
    status: int, code: str
) -> None:
    async with make_client(Calls(problem(status, code))) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_version_definition(spec_id=SPEC, content_version=CV)

    assert (raised.value.status, raised.value.code) == (status, code)


@pytest.mark.parametrize(
    "answer",
    [
        {**VERSION_DEFINITION, "definition": None},
        {**VERSION_DEFINITION, "definition": {"spec_id": SPEC}},
        [],
    ],
    ids=["no-definition", "no-identity", "not-an-object"],
)
async def test_read_version_definition_answer_outside_the_contract_is_invalid(
    answer: object,
) -> None:
    async with make_client(Calls(ok(answer))) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_version_definition(spec_id=SPEC, content_version=CV)

    assert raised.value.code == RESPONSE_INVALID


# post_dataset_edit and describe_dataset

# A route 4 answer dfo-apis' client scenarios record (`answer-definite-fetch`), whose
# part offers each available scope option it does not count on with its ready edit.
V2_ANSWER: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dfo_apis_v2_answer.json").read_text()
)
V2_PART = V2_ANSWER["parts"][0]
V2_EDIT = next(
    alternative["edit"]
    for alternative in V2_PART["alternatives"]
    if alternative.get("id") == "provider:inclusive"
)
V2_DATASET_EDIT = DatasetEdit.model_validate(V2_EDIT)


async def test_post_dataset_edit_posts_the_answers_edit_as_it_is() -> None:
    created = v2_contract.dataset_created(V2_PART["dataset"]["id"])
    calls = Calls(created)

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        dataset = await client.post_dataset_edit(edit=V2_DATASET_EDIT)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/v2/datasets")
    assert body_of(request) == V2_EDIT
    assert PRINCIPAL_HEADER not in request.headers
    assert dataset == created.json()


@pytest.mark.parametrize(
    "answer",
    [
        off_contract(ok({"kind": "base"}), reason=_REFUSED_BODY),
        off_contract(ok([]), reason=_REFUSED_BODY),
    ],
    ids=["no-id", "not-an-object"],
)
async def test_post_dataset_edit_answer_that_names_no_dataset_is_invalid(
    answer: httpx2.Response,
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_edit(edit=V2_DATASET_EDIT)

    assert raised.value.code == RESPONSE_INVALID


async def test_post_dataset_edit_raises_an_option_apis_cannot_apply() -> None:
    async with make_client(Calls(problem_response("requested_option_unavailable"))) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_edit(edit=V2_DATASET_EDIT)

    assert (raised.value.status, raised.value.code) == (422, "requested_option_unavailable")


_V2_WHOLE = {"axis": "donor"}
_MINTED_WHOLE = {
    "axis": "donor",
    "kind": "sum_of_members",
    "option": {"id": "donor:every", "label": "every donor"},
}


async def test_post_dataset_whole_posts_the_base_and_axis_alone() -> None:
    created = v2_contract.dataset_created("spec_" + "c" * 32, whole=_MINTED_WHOLE)
    calls = Calls(created)

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        dataset = await client.post_dataset_whole(base=V2_PART["dataset"]["id"], whole=_V2_WHOLE)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/v2/datasets")
    assert body_of(request) == {"base": V2_PART["dataset"]["id"], "whole": _V2_WHOLE}
    assert dataset == created.json()


@pytest.mark.parametrize(
    "answer",
    [
        off_contract(ok({"kind": "base", "whole": _MINTED_WHOLE}), reason=_REFUSED_BODY),
        ok(v2_contract.dataset("spec_" + "c" * 32)),
    ],
    ids=["no-id", "no-whole"],
)
async def test_post_dataset_whole_answer_without_its_id_or_whole_is_invalid(
    answer: httpx2.Response,
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    assert raised.value.code == RESPONSE_INVALID


@pytest.mark.parametrize(
    ("action", "retryable"), [("fix", False), ("retry", True)], ids=["fix", "retry"]
)
async def test_a_v2_problem_states_its_code_action_cause_pointer_and_alternatives(
    action: str, retryable: bool
) -> None:
    alternative = {
        "relation": "edit",
        "label": "official donors' total",
        "edit": {
            "base": "spec_" + "c" * 32,
            "whole": {"axis": "donor", "option": "donor:official"},
        },
    }
    stated = v2_contract.problem(
        "requested_option_unavailable",
        cause="part_is_whole",
        pointer="/whole",
        alternatives=[alternative],
    )
    body = {**stated, "action": action}
    answer = httpx2.Response(422, json=body, headers={"content-type": "application/problem+json"})

    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    error = raised.value
    assert (error.status, error.code, error.retryable) == (
        422,
        "requested_option_unavailable",
        retryable,
    )
    assert (error.cause, error.pointer, error.alternatives) == (
        "part_is_whole",
        "/whole",
        (alternative,),
    )


async def test_a_v2_problem_states_its_parameter() -> None:
    stated = v2_contract.problem("request_invalid", parameter="view")
    answer = httpx2.Response(400, json=stated, headers={"content-type": "application/problem+json"})

    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    error = raised.value
    assert (error.code, error.parameter, error.pointer) == ("request_invalid", "view", None)


@pytest.mark.parametrize(
    ("call", "setting"),
    [
        (lambda c: c.post_dataset_whole(base=SPEC, whole=_V2_WHOLE), "DFO_V2_MOUNT_DATASETS"),
        (lambda c: c.describe_dataset(dataset_id=SPEC), "DFO_V2_MOUNT_SEARCH"),
    ],
    ids=["route-5", "route-4"],
)
@pytest.mark.parametrize(
    "answer",
    [
        problem_response("not_found"),
        httpx2.Response(404, json={"detail": "Not Found"}),
    ],
    ids=["v2-not-found", "bare-404"],
)
async def test_a_404_from_an_unmounted_v2_route_raises_its_route_group_absent(
    call: Callable[[LiveApisClient], Awaitable[object]], setting: str, answer: httpx2.Response
) -> None:
    calls = Calls(off_contract(answer, reason="an unmounted route group answers a bare 404"))

    async with make_client(calls) as client:
        with pytest.raises(ApisRouteGroupAbsent) as raised:
            await call(client)

    error = raised.value
    assert (error.status, error.code, error.retryable) == (404, ROUTE_GROUP_ABSENT, False)
    assert error.setting == setting
    assert len(calls.requests) == 1


@pytest.mark.parametrize("code", ["dataset_unknown", "version_unknown"])
async def test_an_unknown_base_dataset_is_no_absent_route_group(code: str) -> None:
    answer = problem_response(code)

    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    assert not isinstance(raised.value, ApisRouteGroupAbsent)
    assert raised.value.code == code


def _option_page(kind: str, *items: dict[str, Any], **members: Any) -> dict[str, Any]:
    """A route 7 page of `items`, each of `kind`, held to the contract's `OptionPage`."""
    held = [{"kind": kind, "edits": [], **item} for item in items]
    page = {"items": held, "partial": False, **members}
    v2_contract.check_body("OptionPage", page)
    return page


async def test_read_base_year_options_asks_route_7_for_the_currency_page_by_page() -> None:
    # The edit names a dataset id of the contract's form; `SPEC` is a short stand-in.
    edit = {
        "base": "spec_" + "c" * 32,
        "set": {"unit": {"currency": "EUR", "prices": "constant", "base_year": 2015}},
    }
    first = _option_page(
        "base_year",
        {
            "id": "2015",
            "label": "2015",
            "active": False,
            "edits": [{"label": "2015", "change": "set", "prices": "constant", "edit": edit}],
        },
        next_page_token="t",
    )
    calls = Calls(
        ok(first),
        ok(_option_page("base_year", {"id": "2016", "label": "2016", "active": True, "edits": []})),
    )

    async with make_client(calls) as client:
        items = await client.read_base_year_options(dataset_id=SPEC, currency="EUR")

    assert [item["id"] for item in items] == ["2015", "2016"]
    first_page, second_page = (request.url.params for request in calls.requests)
    assert (first_page["axis"], first_page["currency"], "page_token" in first_page) == (
        "base_year",
        "EUR",
        False,
    )
    assert (second_page["currency"], second_page["page_token"]) == ("EUR", "t")


@pytest.mark.parametrize("read", ["currency", "base_year"])
@pytest.mark.parametrize("code", [WITHDRAWAL_CHECK_FAILED, "observations_withdrawn"])
async def test_amount_options_whose_withdrawals_were_not_checked_are_not_read(
    code: str, read: str
) -> None:
    """An empty list beside `observations_withdrawn` is the list of a withdrawn dataset. One
    beside `withdrawal_check_failed` is no list at all."""
    page = _option_page("entity", partial=True, warnings=[{"code": code, "severity": "warn"}])
    calls = Calls(ok(page))

    async with make_client(calls) as client:
        reads = {
            "currency": lambda: client.read_currency_options(dataset_id=SPEC),
            "base_year": lambda: client.read_base_year_options(dataset_id=SPEC, currency="EUR"),
        }
        if code == WITHDRAWAL_CHECK_FAILED:
            with pytest.raises(LiveApisError) as raised:
                await reads[read]()
            assert (raised.value.code, raised.value.retryable) == (code, True)
        else:
            assert await reads[read]() == []


@pytest.mark.parametrize("partial", [True, False])
async def test_places_are_listed_where_the_withdrawals_were_not_checked(partial: bool) -> None:
    """A role's page under `withdrawal_check_failed` names every place."""
    kenya = {"id": "country/KEN", "label": "Kenya", "edits": []}
    warning = {"code": WITHDRAWAL_CHECK_FAILED, "severity": "warn"}
    calls = Calls(ok(_option_page("entity", kenya, partial=partial, warnings=[warning])))

    async with make_client(calls) as client:
        listed = await client.read_place_options(dataset_id=SPEC, role="recipient", limit=5)

    assert listed == PlaceListing(items=[{"kind": "entity", **kenya}], more=False, partial=partial)


@pytest.mark.parametrize("read", ["currency", "base_year", "role"])
async def test_options_the_engine_refuses_are_asked_for_once(read: str) -> None:
    """A 422 whose action is `stop` is raised with dfo-apis' reason and never repeated."""
    detail = "No base year works for constant prices in this currency."
    refusal = {
        "type": "https://docs.developmentfinance.org/codes/rate_coverage_gap",
        "title": "Rate coverage gap",
        "status": 422,
        "code": "rate_coverage_gap",
        "action": "stop",
        "detail": detail,
        "cause": "deflator_missing",
        "params": {"base_years": []},
    }
    calls = Calls(
        off_contract(
            httpx2.Response(422, json=refusal),
            reason="the copied contract lists no 422 on route 7",
        )
    )

    async with make_client(calls) as client:
        reads = {
            "currency": lambda: client.read_currency_options(dataset_id=SPEC),
            "base_year": lambda: client.read_base_year_options(dataset_id=SPEC, currency="EUR"),
            "role": lambda: client.read_place_options(dataset_id=SPEC, role="recipient", limit=5),
        }
        with pytest.raises(LiveApisError) as raised:
            await reads[read]()

    error = raised.value
    assert (error.code, error.detail, error.retryable) == ("rate_coverage_gap", detail, False)
    assert len(calls.requests) == 1


async def test_an_options_page_repeating_a_page_token_is_invalid() -> None:
    # Calls repeats its last answer, so a client reading on would never stop.
    calls = Calls(
        ok(
            _option_page(
                "base_year",
                {"id": "2015", "label": "2015", "active": True},
                next_page_token="t",
            )
        )
    )

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_base_year_options(dataset_id=SPEC, currency="EUR")

    assert raised.value.code == RESPONSE_INVALID
    assert len(calls.requests) == 2


async def test_describe_dataset_posts_the_base_and_returns_the_answer() -> None:
    calls = Calls(ok(V2_ANSWER))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        answer = await client.describe_dataset(dataset_id=V2_PART["dataset"]["id"])

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/v2/search/resolve")
    assert body_of(request) == {"base": V2_PART["dataset"]["id"]}
    assert answer == V2_ANSWER


async def test_describe_dataset_answer_with_no_parts_is_invalid() -> None:
    answer = off_contract(ok({"status": "complete"}), reason=_REFUSED_BODY)
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.describe_dataset(dataset_id=SPEC)

    assert raised.value.code == RESPONSE_INVALID


@pytest.mark.parametrize(
    ("call", "answer", "status", "code", "retryable"),
    [
        (_refresh, httpx2.Response(502, content=b"bad gateway"), 502, None, True),
        (
            lambda client: client.refresh_frame(spec_id=SPEC, content_version=CV),
            problem(403, "refresh_not_permitted"),
            403,
            "refresh_not_permitted",
            False,
        ),
        (
            lambda client: client.read_stated_scopes(texts=["x" * 2001]),
            problem(400, "request_invalid"),
            400,
            "request_invalid",
            False,
        ),
    ],
    ids=[
        "refresh_frame-502-unparsed",
        "refresh_frame-403",
        "read_stated_scopes-400",
    ],
)
async def test_each_route_raises_the_refusal_apis_answers(
    call: Callable[[LiveApisClient], Awaitable[object]],
    answer: httpx2.Response,
    status: int,
    code: str | None,
    retryable: bool,
) -> None:
    calls = Calls(answer)

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await call(client)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (
        status,
        code,
        retryable,
    )


# refresh_frame


async def test_refresh_frame_sends_the_pair_with_the_live_principal() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls) as client:
        await client.refresh_frame(spec_id=SPEC, content_version=CV)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/api/datasets/frames/refresh")
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert body_of(request) == {"spec_id": SPEC, "content_version": CV}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"status": "current", "frame": FRAME.as_json()}, Current(FRAME)),
        ({"status": "moved", "frame": {"spec_id": SPEC, "content_version": "cv_new"}}, None),
        ({"status": "pending", "operation_id": "op_1", "retry_after_s": 6}, Pending("op_1", 6)),
    ],
)
async def test_refresh_frame_parses_each_status(answer: dict[str, Any], expected: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        result = await client.refresh_frame(spec_id=SPEC, content_version=CV)

    if expected is None:
        assert result == Moved(FramePair(SPEC, "cv_new"))
    else:
        assert result == expected


@pytest.mark.parametrize(
    "answer",
    [
        {"status": "stale", "frame": FRAME.as_json()},
        {"status": "moved"},
        {"status": "pending", "operation_id": "op_1"},
        {"status": "pending", "operation_id": "op_1", "retry_after_s": True},
        ["current"],
    ],
)
async def test_refresh_frame_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert raised.value.code == RESPONSE_INVALID


# read_stated_scopes

# dfo-apis' reading of "net bilateral ODA" (`POST /api/search/stated-scope`).
NET_BILATERAL = {
    "entries": [
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:net",
            "origin": {"kind": "text", "text": "net", "start": 0, "end": 3},
        },
        {
            "axis": "provider",
            "option_id": "provider:bilateral",
            "origin": {"kind": "text", "text": "bilateral", "start": 4, "end": 13},
        },
    ],
    "total": False,
    "sums_providers": False,
    "mentions": ["provider:bilateral"],
}
TOTAL_ODA = {"entries": [], "total": True, "sums_providers": False, "mentions": []}


async def test_read_stated_scopes_reads_each_text_in_order_with_no_principal() -> None:
    calls = Calls(ok({"readings": [NET_BILATERAL, TOTAL_ODA]}))

    async with make_client(calls) as client:
        readings = await client.read_stated_scopes(texts=["net bilateral ODA", "total ODA"])

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/api/search/stated-scope")
    assert PRINCIPAL_HEADER not in request.headers
    assert body_of(request) == {"texts": ["net bilateral ODA", "total ODA"]}
    assert readings == (
        StatedScopeReading(
            entries=(
                StatedScopeEntry(axis="measure_basis", option_id="measure_basis:net", words="net"),
                StatedScopeEntry(
                    axis="provider", option_id="provider:bilateral", words="bilateral"
                ),
            ),
            total=False,
            sums_providers=False,
            mentions=("provider:bilateral",),
        ),
        StatedScopeReading(entries=(), total=True, sums_providers=False, mentions=()),
    )


async def test_read_stated_scopes_reads_named_years_and_projection() -> None:
    projected = {**TOTAL_ODA, "named_years": [2025, 2030], "projection": True}
    calls = Calls(ok({"readings": [projected, TOTAL_ODA]}))

    async with make_client(calls) as client:
        with_fields, without = await client.read_stated_scopes(texts=["a", "b"])

    assert (with_fields.named_years, with_fields.projection) == ((2025, 2030), True)
    assert (without.named_years, without.projection) == ((), False)


async def test_read_stated_scopes_first_party_posts_the_read_route_with_the_principal() -> None:
    """The same body and the same parsed readings as the v1 route, on the first-party
    path and with the datasets principal."""
    answer = ok({"readings": [NET_BILATERAL, TOTAL_ODA]})
    v1, first_party = Calls(answer), Calls(answer)

    async with make_client(v1) as client:
        expected = await client.read_stated_scopes(texts=["net bilateral ODA", "total ODA"])
    async with make_client(first_party) as client:
        readings = await client.read_stated_scopes(
            texts=["net bilateral ODA", "total ODA"], first_party=True
        )

    (request,) = first_party.requests
    assert (request.method, request.url.path) == ("POST", "/api/search/stated-scope-read")
    assert request.headers[PRINCIPAL_HEADER] == DATASETS_PRINCIPAL
    assert body_of(request) == body_of(v1.requests[0])
    assert readings == expected


async def test_read_stated_scopes_first_party_needs_the_datasets_principal() -> None:
    calls = Calls(ok({"readings": [TOTAL_ODA]}))

    async with make_client(calls, datasets_principal=None) as client:
        with pytest.raises(LiveApisNotConfigured):
            await client.read_stated_scopes(texts=["total ODA"], first_party=True)

    assert calls.requests == []


@pytest.mark.parametrize(
    ("answer", "code"),
    [(problem(403, "forbidden"), "forbidden"), (problem(404, "not_found"), "not_found")],
    ids=["not-the-publish-principal", "v2-search-mount-off"],
)
async def test_read_stated_scopes_first_party_refusals_raise_the_apis_error(
    answer: httpx2.Response, code: str
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_stated_scopes(texts=["total ODA"], first_party=True)

    assert (raised.value.status, raised.value.code) == (answer.status_code, code)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"readings": [NET_BILATERAL]}, id="one-reading-short"),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "named_years": ["2025"]}]}, id="named-years"
        ),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "projection": "yes"}]}, id="projection"
        ),
        pytest.param({"readings": [NET_BILATERAL, {**TOTAL_ODA, "total": "yes"}]}, id="total"),
        pytest.param({"readings": [NET_BILATERAL, {**TOTAL_ODA, "mentions": [1]}]}, id="mention"),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "sums_providers": None}]},
            id="sums-providers",
        ),
        pytest.param(
            {"readings": [{**NET_BILATERAL, "entries": [{"axis": "provider"}]}, TOTAL_ODA]},
            id="entry",
        ),
        pytest.param({"read": []}, id="no-readings"),
    ],
)
async def test_read_stated_scopes_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_stated_scopes(texts=["net bilateral ODA", "total ODA"])

    assert raised.value.code == RESPONSE_INVALID


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (408, True), (503, True), (400, False), (404, False), (403, False)],
)
async def test_a_refusal_with_no_problem_document_is_retryable_where_it_can_pass(
    status: int, retryable: bool
) -> None:
    calls = Calls(httpx2.Response(status, text="Too Many Requests"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_stated_scopes(texts=["total ODA"])

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (
        status,
        None,
        retryable,
    )


# read_place_options


@pytest.mark.parametrize(
    ("limit", "pages", "listed", "truncated"),
    [
        (5, 2, ["country/KEN", "country/UGA", "country/TZA"], False),
        (2, 2, ["country/KEN", "country/UGA"], True),
        (1, 1, ["country/KEN"], True),
    ],
    ids=["every-page", "cut-on-the-second-page", "cut-on-the-first-page"],
)
async def test_read_place_options_reads_route_7_for_the_role_until_its_limit(
    limit: int, pages: int, listed: list[str], truncated: bool
) -> None:
    """Route 7 is read page by page for the role, and stops once more places than
    `limit` are listed, which it reports as truncated. A read is partial when a page of it
    is."""
    first = _option_page(
        "entity",
        {"id": "country/KEN", "label": "Kenya", "coverage": {"from": 2000, "to": 2023}},
        {"id": "country/UGA", "label": "Uganda"},
        next_page_token="t",
    )
    last = _option_page("entity", {"id": "country/TZA", "label": "Tanzania"}, partial=True)
    calls = Calls(ok(first), ok(last))

    async with make_client(calls) as client:
        read = await client.read_place_options(dataset_id=SPEC, role="recipient", limit=limit)

    assert ([item["id"] for item in read.items], read.more) == (listed, truncated)
    assert read.partial is (pages == 2)
    assert len(calls.requests) == pages
    for request in calls.requests:
        assert (request.method, request.url.path) == ("GET", f"/v2/datasets/{SPEC}/options")
        assert request.url.params["axis"] == "recipient"
    if pages == 2:
        assert calls.requests[1].url.params["page_token"] == "t"


@pytest.mark.parametrize(
    "target",
    [
        "/api/graph/sources",
        "https://elsewhere.test/v2/datasets/{canonical}/options",
        "/v2/datasets/{canonical}/options?axis=provider&page_size=500",
    ],
    ids=["v1-route", "external-origin", "different-axis"],
)
async def test_read_place_options_refuses_unrelated_redirects(target: str) -> None:
    canonical = "spec_" + "e" * 32
    first = f"/v2/datasets/{SPEC}/options"
    calls = Calls(
        httpx2.Response(308, headers={"Location": target.format(canonical=canonical)}),
        ok(_option_page("entity", {"id": "country/KEN", "label": "Kenya"})),
    )

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_place_options(dataset_id=SPEC, role="recipient", limit=10)

    assert raised.value.code == RESPONSE_INVALID
    assert [request.url.path for request in calls.requests] == [first]


async def test_read_place_options_follows_the_canonical_dataset_for_the_same_query() -> None:
    canonical = "spec_" + "e" * 32
    target = f"/v2/datasets/{canonical}/options"
    calls = Calls(
        httpx2.Response(308, headers={"Location": f"{target}?axis=recipient&page_size=500"}),
        ok(_option_page("entity", {"id": "country/KEN", "label": "Kenya"}, next_page_token="t")),
        ok(_option_page("entity", {"id": "country/UGA", "label": "Uganda"})),
    )

    async with make_client(calls) as client:
        options = await client.read_place_options(dataset_id=SPEC, role="recipient", limit=10)

    assert [item["id"] for item in options.items] == ["country/KEN", "country/UGA"]
    assert [request.url.path for request in calls.requests] == [
        f"/v2/datasets/{SPEC}/options",
        target,
        target,
    ]
    assert calls.requests[-1].url.params["page_token"] == "t"


@pytest.mark.parametrize(
    "answer",
    [{"options": {"items": []}}, {"items": "country/KEN"}, {"items": ["country/KEN"]}],
    ids=["v1-options", "items-text", "item-text"],
)
async def test_read_place_options_page_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(off_contract(ok(answer), reason=_REFUSED_BODY))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_place_options(dataset_id=SPEC, role="recipient", limit=10)

    assert raised.value.code == RESPONSE_INVALID


# principals


@pytest.mark.parametrize("principal", [None, "", "  "])
async def test_a_refresh_refuses_an_unset_live_principal_before_any_request(
    principal: str | None,
) -> None:
    calls = Calls(ok({}))
    auth = CountingAuth()

    async with make_client(calls, live_refresh_principal=principal, auth=auth) as client:
        with pytest.raises(LiveApisNotConfigured, match="LIVE_REFRESH_PRINCIPAL"):
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert calls.requests == []
    assert auth.calls == 0


async def test_a_refresh_sends_the_invoker_id_token_beside_the_principal() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async def cloud_run_auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer header.payload.signature"}

    async with make_client(calls, auth=cloud_run_auth) as client:
        await _refresh(client)

    (request,) = calls.requests
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert request.headers[SERVICE_TOKEN_HEADER] == "header.payload.signature"
    assert request.headers[TOKEN_HEADER] == "Bearer header.payload.signature"


async def test_no_principal_value_reaches_an_error_message_or_repr() -> None:
    answers: list[tuple[httpx2.Response | Exception, Callable[[LiveApisClient], Any]]] = [
        (
            problem(403, "refresh_not_permitted"),
            lambda c: c.refresh_frame(spec_id=SPEC, content_version=CV),
        ),
        (
            problem(403, "publish_not_permitted"),
            lambda c: c.read_stated_scopes(texts=["aid"], first_party=True),
        ),
        (httpx2.ConnectError("refused"), _refresh),
        (httpx2.Response(502, content=b"bad gateway"), _refresh),
    ]
    for answer, call in answers:
        async with make_client(Calls(answer)) as client:
            with pytest.raises(LiveApisError) as raised:
                await call(client)
            texts = [
                str(raised.value),
                repr(raised.value),
                repr(client),
                *map(str, raised.value.args),
            ]
            assert all(
                DATASETS_PRINCIPAL not in text and LIVE_PRINCIPAL not in text for text in texts
            )


# auth hook


async def test_auth_headers_ride_every_route_once_per_call_beside_the_principal() -> None:
    calls = Calls(
        problem(503, "service_unavailable", retryable=True),
        ok({"status": "current", "frame": FRAME.as_json()}),
        ok({"doors": []}),
    )
    auth = CountingAuth()

    async with make_client(calls, auth=auth, max_attempts=3) as client:
        await client.refresh_frame(spec_id=SPEC, content_version=CV)
        await client.read_search_doors()

    sent = [
        (
            r.url.path.rsplit("/", 1)[-1],
            r.headers.get(TOKEN_HEADER),
            r.headers.get(PRINCIPAL_HEADER),
        )
        for r in calls.requests
    ]
    assert sent == [
        ("refresh", "Bearer token-1", LIVE_PRINCIPAL),
        ("refresh", "Bearer token-1", LIVE_PRINCIPAL),
        ("capabilities", "Bearer token-2", None),
    ]


async def _failing_auth() -> Mapping[str, str]:
    raise ApisAuthError("metadata server answered 500")


async def test_a_failed_mint_is_unreachable_and_sends_nothing() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls, auth=_failing_auth, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await _refresh(client)

    assert (raised.value.status, raised.value.retryable) == (None, True)
    assert isinstance(raised.value.__cause__, ApisAuthError)
    assert calls.requests == []


# failures


async def test_transport_failure_raises_unreachable_after_the_attempts() -> None:
    calls = Calls(httpx2.ConnectError("refused"))

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (None, None, True)
    assert len(calls.requests) == 3


@pytest.mark.parametrize(
    "fault",
    [httpx2.DecodingError("bad gzip"), httpx2.TooManyRedirects("loop")],
    ids=["undecodable-body", "redirect-loop"],
)
async def test_an_answer_no_retry_mends_raises_response_invalid_at_once(
    fault: httpx2.HTTPError,
) -> None:
    calls = Calls(fault)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisUnreadableAnswerError) as raised:
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert (raised.value.code, raised.value.retryable) == (RESPONSE_INVALID, False)
    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        httpx2.Response(429, headers={"Retry-After": "1"}, text="slow down"),
        problem(429, "rate_limited", retryable=True),
        httpx2.Response(408, text="timeout"),
        problem(503, "service_unavailable", retryable=True),
    ],
    ids=["429-retry-after", "429-problem", "408", "503-problem"],
)
async def test_a_transient_answer_is_retried_after_the_jittered_backoff(
    answer: httpx2.Response,
) -> None:
    """A retryable 5xx, or a 408 or 429, is retried in place after the jittered backoff (up
    to 1 s here), and no sooner than the `Retry-After` of an answer with no problem body."""
    calls = Calls(answer, ok({"status": "current", "frame": FRAME.as_json()}))
    slept: list[float] = []

    async with make_client(calls, max_attempts=3, slept=slept) as client:
        result = await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert result == Current(FRAME)
    assert len(calls.requests) == 2
    assert len(slept) == 1
    assert float(answer.headers.get("Retry-After", 0)) <= slept[0] <= 1.0


@pytest.mark.parametrize(
    "answer",
    [
        problem(409, "render_target_mismatch"),
        problem(500, "internal_error"),
        httpx2.Response(425, text="too early"),
        httpx2.Response(429, headers={"Retry-After": "30"}, text="slow down"),
    ],
    ids=["refusal-4xx", "non-retryable-5xx", "bare-4xx", "wait-past-the-backoff"],
)
async def test_a_refusal_that_repeats_is_not_retried(answer: httpx2.Response) -> None:
    calls = Calls(answer)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisError):
            await _refresh(client)

    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    ("headers", "members", "left_s", "waited"),
    [
        pytest.param({}, {"retry_after": 1}, None, [1.0, 1.0], id="within-the-backoff"),
        pytest.param({}, {"retry_after": 3600}, None, [], id="past-the-backoff"),
        pytest.param({"Retry-After": "3600"}, {}, None, [], id="header"),
        pytest.param({}, {"retry_after": 1}, 0.5, [], id="past-the-deadline"),
    ],
)
async def test_a_v2_problem_is_repeated_no_sooner_than_the_wait_it_states(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    members: dict[str, int],
    left_s: float | None,
    waited: list[float],
) -> None:
    monkeypatch.setattr("common.http.random.uniform", lambda low, _high: low)
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    calls = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return problem_response("rate_limited", headers=headers, **members)

    deadline = None if left_s is None else CallDeadline.after(left_s)
    async with LiveApisClient(
        base_url="http://apis", transport=StubTransport(reply, apis="http://apis"), sleep=sleep
    ) as client:
        with use_call_deadline(deadline), pytest.raises(LiveApisError) as raised:
            await client.read_dataset_definition(dataset_id=SPEC)

    stated = members.get("retry_after", 3600)
    assert (raised.value.action, raised.value.retry_after_s) == ("retry", stated)
    assert slept == waited
    assert len(calls) == len(waited) + 1


async def test_an_id_cannot_alter_the_route() -> None:
    calls = Calls(problem(404, SPEC_NOT_FOUND))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError):
            await client.read_version_definition(spec_id="spec_x/../ops_y", content_version=CV)

    assert calls.requests[0].url.raw_path == (
        f"/api/datasets/spec_x%2F..%2Fops_y/{CV}/definition".encode()
    )
