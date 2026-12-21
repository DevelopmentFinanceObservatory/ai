"""`common.apis.client`: each route's request and its parsing of answers and refusals."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis import client as live_apis
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError, AuthProvider
from common.apis.client import (
    PRINCIPAL_HEADER,
    RECIPE_NOT_FOUND,
    SPEC_NOT_FOUND,
    LiveApisClient,
)
from common.apis.edit import DatasetEdit
from common.apis.errors import (
    RESPONSE_INVALID,
    ROUTE_GROUP_ABSENT,
    ApisRouteGroupAbsent,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
)
from common.apis.models import (
    Current,
    DatasetVersion,
    FramePair,
    Moved,
    Pending,
    StatedScopeEntry,
    StatedScopeReading,
)
from common.service.call_limit import CallDeadline, use_call_deadline
from testkit import v2_contract
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

DATASETS_PRINCIPAL = "datasets-principal-7f3a"
LIVE_PRINCIPAL = "live-principal-91bc"
OPS = "ops_" + "a" * 16
OCV = "ocv_" + "b" * 16
SPEC = "spec_" + "c" * 32
CV = "cv_" + "d" * 16
FRAME = FramePair(spec_id=SPEC, content_version=CV)
RECIPE: dict[str, Any] = {
    "schema_version": 1,
    "normal_form_hash": "rnf_" + "0" * 32,
    "replay_key": "rpk_" + "1" * 32,
    "execution_identity": "engine|grammar|reduction",
    "tree": {"frame": OPS},
    "roots": [],
    "anchor": None,
}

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
    clock: Callable[[], float] | None = None,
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
        **({} if clock is None else {"clock": clock}),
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


def body_of(request: httpx2.Request) -> Any:
    return json.loads(request.content)


# read_recipe


async def test_read_recipe_returns_the_stored_body() -> None:
    calls = Calls(ok(RECIPE))

    async with make_client(calls) as client:
        recipe = await client.read_recipe(spec_id=OPS, content_version=OCV)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("GET", f"/api/datasets/frames/{OPS}/{OCV}/recipe")
    assert request.headers[PRINCIPAL_HEADER] == DATASETS_PRINCIPAL
    assert recipe == RECIPE


async def test_read_recipe_is_none_on_recipe_not_found() -> None:
    calls = Calls(problem(404, RECIPE_NOT_FOUND))

    async with make_client(calls) as client:
        assert await client.read_recipe(spec_id=OPS, content_version=OCV) is None


async def test_read_recipe_raises_other_refusals() -> None:
    calls = Calls(problem(403, "publish_not_permitted"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_recipe(spec_id=OPS, content_version=OCV)

    assert (raised.value.status, raised.value.code) == (403, "publish_not_permitted")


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
    stored = {"id": V2_PART["dataset"]["id"], "kind": "base"}
    calls = Calls(ok(stored, status=201))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        dataset = await client.post_dataset_edit(edit=V2_DATASET_EDIT)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/v2/datasets")
    assert body_of(request) == V2_EDIT
    assert PRINCIPAL_HEADER not in request.headers
    assert dataset == stored


@pytest.mark.parametrize("answer", [{"kind": "base"}, []], ids=["no-id", "not-an-object"])
async def test_post_dataset_edit_answer_outside_the_contract_is_invalid(answer: object) -> None:
    async with make_client(Calls(off_contract(ok(answer), reason=_REFUSED_BODY))) as client:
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
    stored = {"id": SPEC, "kind": "base", "whole": _MINTED_WHOLE}
    calls = Calls(ok(stored, status=201))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        dataset = await client.post_dataset_whole(base=V2_PART["dataset"]["id"], whole=_V2_WHOLE)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/v2/datasets")
    assert body_of(request) == {"base": V2_PART["dataset"]["id"], "whole": _V2_WHOLE}
    assert dataset == stored


@pytest.mark.parametrize(
    "answer",
    [{"kind": "base", "whole": _MINTED_WHOLE}, {"id": SPEC, "kind": "base"}],
    ids=["no-id", "no-whole"],
)
async def test_post_dataset_whole_answer_outside_the_contract_is_invalid(answer: object) -> None:
    async with make_client(Calls(off_contract(ok(answer), reason=_REFUSED_BODY))) as client:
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


async def test_a_v2_problem_states_its_parameter_and_params() -> None:
    stated = v2_contract.problem(
        "request_invalid", parameter="view", params={"rows_estimated": 9, "cap": 5}
    )
    answer = httpx2.Response(400, json=stated, headers={"content-type": "application/problem+json"})

    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    error = raised.value
    assert (error.code, error.parameter, error.pointer) == ("request_invalid", "view", None)
    assert error.params == {"rows_estimated": 9, "cap": 5}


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


async def test_an_unknown_base_dataset_is_no_absent_route_group() -> None:
    answer = problem_response("dataset_unknown")

    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.post_dataset_whole(base=SPEC, whole=_V2_WHOLE)

    assert not isinstance(raised.value, ApisRouteGroupAbsent)
    assert raised.value.code == "dataset_unknown"


def _option_page(kind: str, *items: dict[str, Any], **members: Any) -> dict[str, Any]:
    """A route 7 page of `items`, each of `kind`, held to the contract's `OptionPage`."""
    page = {"items": [{"kind": kind, **item} for item in items], "partial": False, **members}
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
        {"id": "2015", "label": "2015", "active": False, "edit": edit},
        next_page_token="t",
    )
    calls = Calls(
        ok(first), ok(_option_page("base_year", {"id": "2016", "label": "2016", "active": True}))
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


async def test_an_options_page_repeating_a_page_token_is_invalid() -> None:
    # Calls repeats its last answer, so a client reading on would never stop.
    calls = Calls(
        ok(_option_page("base_year", {"id": "2015", "label": "2015"}, next_page_token="t"))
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


# find_replay


async def test_find_replay_returns_the_frame() -> None:
    key = "rpk_" + "1" * 32
    calls = Calls(ok({"spec_id": OPS, "content_version": OCV}))

    async with make_client(calls) as client:
        found = await client.find_replay(replay_key=key)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("GET", f"/api/datasets/recipes/replays/{key}")
    assert request.headers[PRINCIPAL_HEADER] == DATASETS_PRINCIPAL
    assert found == FramePair(OPS, OCV)


async def test_find_replay_is_none_on_recipe_not_found() -> None:
    calls = Calls(problem(404, RECIPE_NOT_FOUND))

    async with make_client(calls) as client:
        assert await client.find_replay(replay_key="rpk_" + "1" * 32) is None


# list_versions

_GROUPBY = {"by": ["recipient"], "op": "sum"}


def versions_page(
    versions: list[dict[str, Any]], *, next_cursor: object = None, complete: object = True
) -> httpx2.Response:
    return ok(
        {
            "schema_version": 1,
            "spec_id": SPEC,
            "versions": versions,
            "next_cursor": next_cursor,
            "complete": complete,
        }
    )


def plain(content_version: str) -> dict[str, Any]:
    return {
        "content_version": content_version,
        "base_content_version": None,
        "rendering": "plain",
        "groupby": None,
    }


async def test_list_versions_parses_newest_first_with_base_versions_and_no_credential() -> None:
    calls = Calls(
        versions_page(
            [
                {
                    "content_version": "cv_5",
                    "base_content_version": "cv_1",
                    "rendering": "groupby",
                    "groupby": _GROUPBY,
                    "without_party_totals": True,
                },
                {
                    "content_version": "cv_4",
                    "base_content_version": "cv_1",
                    "rendering": "without_party_totals",
                    "groupby": None,
                    "without_party_totals": True,
                },
                {
                    "content_version": "cv_3",
                    "base_content_version": "cv_1",
                    "rendering": "not_recorded",
                    "groupby": None,
                },
                {
                    "content_version": "cv_2",
                    "base_content_version": "cv_1",
                    "rendering": "groupby",
                    "groupby": _GROUPBY,
                },
                plain("cv_1"),
            ]
        )
    )

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        versions = await client.list_versions(spec_id=SPEC)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("GET", f"/api/datasets/{SPEC}/versions")
    assert not request.url.params
    assert PRINCIPAL_HEADER not in request.headers
    assert versions == (
        DatasetVersion("cv_5", "cv_1", "groupby", _GROUPBY, without_party_totals=True),
        DatasetVersion("cv_4", "cv_1", "without_party_totals", None, without_party_totals=True),
        DatasetVersion("cv_3", "cv_1", "not_recorded", None),
        DatasetVersion("cv_2", "cv_1", "groupby", _GROUPBY),
        DatasetVersion("cv_1", None, "plain", None),
    )


@pytest.mark.parametrize(
    "listed",
    [{"enrichment_stamp": "ens_1"}, {}, {"enrichment_stamp": 7}],
    ids=["stamp-listed", "no-stamp-listed", "stamp-not-text"],
)
async def test_list_versions_carries_each_versions_own_stamp(listed: dict[str, Any]) -> None:
    calls = Calls(
        ok(
            {
                "schema_version": 1,
                "spec_id": SPEC,
                "versions": [
                    {
                        "content_version": "cv_2",
                        "base_content_version": None,
                        "rendering": "plain",
                        "enrichment_stamp": "ens_2",
                    },
                    {"content_version": "cv_1", "base_content_version": None, "rendering": "plain"},
                ],
                "next_cursor": None,
                "complete": True,
                **listed,
            }
        )
    )

    async with make_client(calls) as client:
        versions = await client.list_versions(spec_id=SPEC)

    assert [version.enrichment_stamp for version in versions] == ["ens_2", None]


@pytest.mark.parametrize(
    "version",
    [
        {"content_version": "cv_1", "base_content_version": None},
        {"content_version": "cv_1", "base_content_version": None, "rendering": "summed"},
        {"content_version": "cv_2", "base_content_version": "cv_1", "rendering": "groupby"},
        {
            "content_version": "cv_1",
            "base_content_version": None,
            "rendering": "plain",
            "groupby": {"by": ["recipient"], "op": "sum"},
        },
        {
            "content_version": "cv_2",
            "base_content_version": "cv_1",
            "rendering": "without_party_totals",
            "groupby": {"by": ["recipient"], "op": "sum"},
            "without_party_totals": True,
        },
        {
            "content_version": "cv_2",
            "base_content_version": "cv_1",
            "rendering": "without_party_totals",
            "groupby": None,
            "without_party_totals": "true",
        },
    ],
    ids=[
        "no_rendering",
        "unknown_rendering",
        "groupby_without_one",
        "plain_with_groupby",
        "cut_with_groupby",
        "flag_not_a_boolean",
    ],
)
async def test_list_versions_refuses_a_version_outside_the_contract(
    version: dict[str, Any],
) -> None:
    calls = Calls(versions_page([version]))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as refused:
            await client.list_versions(spec_id=SPEC)

    assert refused.value.code == RESPONSE_INVALID


async def test_list_versions_follows_each_cursor_and_joins_the_pages_in_order() -> None:
    calls = Calls(
        versions_page([plain("cv_3"), plain("cv_2")], next_cursor="c1", complete=False),
        versions_page([plain("cv_1")], next_cursor="c2", complete=False),
        versions_page([plain("cv_0")]),
    )

    async with make_client(calls) as client:
        versions = await client.list_versions(spec_id=SPEC)

    assert [version.content_version for version in versions] == ["cv_3", "cv_2", "cv_1", "cv_0"]
    assert [request.url.path for request in calls.requests] == [
        f"/api/datasets/{SPEC}/versions"
    ] * 3
    assert [dict(request.url.params) for request in calls.requests] == [
        {},
        {"cursor": "c1"},
        {"cursor": "c2"},
    ]


async def test_list_versions_of_a_dataset_holding_none_is_empty() -> None:
    calls = Calls(versions_page([]))

    async with make_client(calls) as client:
        assert await client.list_versions(spec_id=SPEC) == ()


async def test_list_versions_of_an_id_apis_registers_no_dataset_under_is_empty() -> None:
    calls = Calls(problem(404, SPEC_NOT_FOUND))

    async with make_client(calls) as client:
        assert await client.list_versions(spec_id=SPEC) == ()


async def test_list_versions_raises_a_dataset_gone_after_its_first_page() -> None:
    calls = Calls(
        versions_page([plain("cv_1")], next_cursor="c1", complete=False),
        problem(404, SPEC_NOT_FOUND),
    )

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.list_versions(spec_id=SPEC)

    assert (raised.value.status, raised.value.code) == (404, SPEC_NOT_FOUND)


def _list_versions(client: LiveApisClient) -> Awaitable[object]:
    return client.list_versions(spec_id=SPEC)


@pytest.mark.parametrize(
    ("call", "answer", "status", "code", "retryable"),
    [
        (_list_versions, problem(409, "identity_quarantined"), 409, "identity_quarantined", False),
        (_list_versions, problem(400, "request_invalid"), 400, "request_invalid", False),
        (_list_versions, httpx2.Response(502, content=b"bad gateway"), 502, None, True),
        (
            lambda client: client.refresh_frame(spec_id=SPEC, content_version=CV),
            problem(403, "refresh_not_permitted"),
            403,
            "refresh_not_permitted",
            False,
        ),
        (
            lambda client: client.render(component_id="cmp_1", revision=3, frame=FRAME),
            problem(409, "render_target_mismatch"),
            409,
            "render_target_mismatch",
            False,
        ),
        (
            lambda client: client.read_stated_scopes(texts=["x" * 2001]),
            problem(400, "request_invalid"),
            400,
            "request_invalid",
            False,
        ),
        (
            lambda client: client.read_component(component_id="cmp_1", revision=9),
            problem(404, "not_found"),
            404,
            "not_found",
            False,
        ),
    ],
    ids=[
        "list_versions-409",
        "list_versions-400",
        "list_versions-502-unparsed",
        "refresh_frame-403",
        "render-409",
        "read_stated_scopes-400",
        "read_component-404",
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


@pytest.mark.parametrize(
    "pages",
    [
        [versions_page([plain("cv_1")], next_cursor=None, complete=False)],
        [versions_page([plain("cv_1")], next_cursor="", complete=False)],
        [versions_page([plain("cv_1")], next_cursor="c1", complete=True)],
        [versions_page([plain("cv_1")], complete=None)],
        [versions_page([], next_cursor="c1", complete=False)],
        [
            versions_page([plain("cv_2")], next_cursor="c1", complete=False),
            versions_page([plain("cv_1")], next_cursor="c1", complete=False),
        ],
    ],
    ids=[
        "incomplete_without_cursor",
        "incomplete_with_blank_cursor",
        "complete_with_cursor",
        "no_complete",
        "incomplete_and_empty",
        "cursor_repeated",
    ],
)
async def test_list_versions_refuses_a_page_outside_the_contract(
    pages: list[httpx2.Response],
) -> None:
    calls = Calls(*pages)

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as refused:
            await client.list_versions(spec_id=SPEC)

    assert refused.value.code == RESPONSE_INVALID
    assert len(calls.requests) == len(pages)


async def test_list_versions_refuses_a_walk_past_the_page_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_apis, "VERSIONS_MAX_PAGES", 3)
    requests: list[httpx2.Request] = []

    def endless(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return versions_page(
            [plain(f"cv_{len(requests)}")], next_cursor=f"c{len(requests)}", complete=False
        )

    async with make_client(endless) as client:
        with pytest.raises(LiveApisError) as refused:
            await client.list_versions(spec_id=SPEC)

    assert refused.value.code == RESPONSE_INVALID
    assert len(requests) == 3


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


# render


async def test_render_returns_the_answer_untouched() -> None:
    answer = {
        "component_id": "cmp_1",
        "revision": 3,
        "payload": {"provenance": {"refreshed_from": 3}},
        "fact_summary": {},
        "provenance": {"inputs": [FRAME.as_json()], "refreshed_from": 3},
    }
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        rendered = await client.render(component_id="cmp_1", revision=3, frame=FRAME)

    (request,) = calls.requests
    assert (request.method, request.url.path) == (
        "POST",
        "/api/presentation/components/cmp_1/revisions/3/render",
    )
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert body_of(request) == {"frame": FRAME.as_json()}
    assert rendered == answer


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
    `limit` are listed, which it reports as truncated."""
    first = _option_page(
        "entity",
        {"id": "country/KEN", "label": "Kenya", "coverage": {"from": 2000, "to": 2023}},
        {"id": "country/UGA", "label": "Uganda"},
        next_page_token="t",
    )
    calls = Calls(ok(first), ok(_option_page("entity", {"id": "country/TZA", "label": "Tanzania"})))

    async with make_client(calls) as client:
        items, more = await client.read_place_options(
            dataset_id=SPEC, role="recipient", limit=limit
        )

    assert ([item["id"] for item in items], more) == (listed, truncated)
    assert len(calls.requests) == pages
    for request in calls.requests:
        assert (request.method, request.url.path) == ("GET", f"/v2/datasets/{SPEC}/options")
        assert request.url.params["axis"] == "recipient"
    if pages == 2:
        assert calls.requests[1].url.params["page_token"] == "t"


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


# stream_render_data


async def test_stream_render_data_yields_the_bytes_and_forwardable_headers() -> None:
    calls = Calls(
        httpx2.Response(
            200,
            content=b"a,b\n1,2\n",
            headers={
                "content-type": "text/csv",
                "content-disposition": 'attachment; filename="x.csv"',
            },
        )
    )

    async with (
        make_client(calls) as client,
        client.stream_render_data(
            component_id="cmp_1", revision=3, frame=FRAME, format="csv", bundle=False
        ) as stream,
    ):
        data = b"".join([chunk async for chunk in stream.chunks])

    (request,) = calls.requests
    assert (request.method, request.url.path) == (
        "GET",
        "/api/presentation/components/cmp_1/revisions/3/render/data",
    )
    assert dict(request.url.params) == {
        "spec_id": SPEC,
        "content_version": CV,
        "format": "csv",
        "bundle": "false",
    }
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert data == b"a,b\n1,2\n"
    assert stream.content_type == "text/csv"
    assert stream.content_disposition == 'attachment; filename="x.csv"'
    assert stream.content_length == len(data)


async def test_stream_render_data_omits_unset_options() -> None:
    calls = Calls(httpx2.Response(200, content=b"x"))

    async with (
        make_client(calls) as client,
        client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME),
    ):
        pass

    assert set(calls.requests[0].url.params) == {"spec_id", "content_version"}


async def test_stream_render_data_refusal_raises_on_entry() -> None:
    calls = Calls(problem(409, "render_target_mismatch"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
                pytest.fail("a refused stream must not open")

    assert (raised.value.status, raised.value.code) == (409, "render_target_mismatch")


async def test_stream_render_data_transport_failure_is_unreachable() -> None:
    calls = Calls(httpx2.ConnectError("refused"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisTransportError):
            async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
                pytest.fail("an unreachable stream must not open")


@pytest.mark.parametrize(
    "fault",
    [httpx2.DecodingError("bad gzip"), httpx2.TooManyRedirects("loop")],
    ids=["undecodable-body", "redirect-loop"],
)
async def test_stream_render_data_answer_unreadable_is_response_invalid(
    fault: httpx2.HTTPError,
) -> None:
    calls = Calls(fault)

    async with make_client(calls) as client:
        with pytest.raises(LiveApisUnreadableAnswerError) as raised:
            async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
                pytest.fail("an unreadable stream must not open")

    assert (raised.value.code, raised.value.retryable) == (RESPONSE_INVALID, False)


# read_component


async def test_read_component_needs_no_credential_and_returns_the_frame_and_body() -> None:
    answer = {
        "component_id": "cmp_1",
        "revision": 2,
        "stored_intent": {"type": "stat_card", "frame_ref": FRAME.as_json()},
        "resolved_payload": {},
    }
    calls = Calls(ok(answer))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        read = await client.read_component(component_id="cmp_1", revision=2)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("GET", "/api/presentation/components/cmp_1")
    assert dict(request.url.params) == {"revision": "2"}
    assert PRINCIPAL_HEADER not in request.headers
    assert read.frame_ref == FRAME
    assert read.body == answer


async def test_read_component_without_a_revision_sends_no_query_and_no_frame_is_none() -> None:
    calls = Calls(ok({"component_id": "cmp_1", "stored_intent": {"type": "note_narration"}}))

    async with make_client(calls) as client:
        read = await client.read_component(component_id="cmp_1")

    assert not calls.requests[0].url.params
    assert read.frame_ref is None


# analysis_execution_identity

IDENTITY = {
    "engine_version": "0.9.1",
    "frame_grammar_version": "1.2.0",
    "reduction_policy_version": "0.2.0",
}


def capabilities(document: dict[str, Any], *, cache_control: str | None) -> httpx2.Response:
    headers = {} if cache_control is None else {"cache-control": cache_control}
    return httpx2.Response(200, json=document, headers=headers)


async def test_the_execution_identity_is_read_without_a_credential_and_kept_for_its_max_age() -> (
    None
):
    calls = Calls(
        capabilities(
            {"capability_version": "1", "analysis_execution_identity": IDENTITY},
            cache_control="public, max-age=300",
        )
    )
    now = [0.0]

    async with make_client(
        calls, datasets_principal=None, live_refresh_principal=None, clock=lambda: now[0]
    ) as client:
        first = await client.analysis_execution_identity()
        now[0] = 299.0
        kept = await client.analysis_execution_identity()
        now[0] = 300.0
        read_again = await client.analysis_execution_identity()

    assert first == kept == read_again == IDENTITY
    assert [request.url.path for request in calls.requests] == ["/api/datasets/capabilities"] * 2
    assert PRINCIPAL_HEADER not in calls.requests[0].headers


@pytest.mark.parametrize(
    "answer",
    [
        capabilities({"capability_version": "1"}, cache_control="public, max-age=300"),
        capabilities(
            {"analysis_execution_identity": {"engine_version": 1}}, cache_control="max-age=300"
        ),
        capabilities({"analysis_execution_identity": "0.9.1|1.2.0|0.2.0"}, cache_control=None),
    ],
    ids=["absent", "not-strings", "not-an-object"],
)
async def test_a_document_naming_no_execution_identity_answers_none(
    answer: httpx2.Response,
) -> None:
    async with make_client(Calls(answer)) as client:
        assert await client.analysis_execution_identity() is None


@pytest.mark.parametrize(
    "failure",
    [problem(503, "internal_error"), httpx2.ConnectError("refused"), ok([1, 2])],
    ids=["refused", "unreachable", "not-a-document"],
)
async def test_a_failed_read_answers_none_and_is_not_kept(
    failure: httpx2.Response | Exception,
) -> None:
    calls = Calls(
        failure,
        capabilities({"analysis_execution_identity": IDENTITY}, cache_control="max-age=300"),
    )

    async with make_client(calls) as client:
        failed = await client.analysis_execution_identity()
        read = await client.analysis_execution_identity()

    assert (failed, read) == (None, IDENTITY)
    assert len(calls.requests) == 2


async def test_without_a_max_age_the_execution_identity_is_read_on_every_call() -> None:
    calls = Calls(capabilities({"analysis_execution_identity": IDENTITY}, cache_control="no-cache"))

    async with make_client(calls) as client:
        for _ in range(2):
            assert await client.analysis_execution_identity() == IDENTITY

    assert len(calls.requests) == 2


# principals


@pytest.mark.parametrize("principal", [None, "", "  "])
async def test_recipe_routes_refuse_an_unset_datasets_principal_before_any_request(
    principal: str | None,
) -> None:
    calls = Calls(ok({}))

    async with make_client(calls, datasets_principal=principal) as client:
        for call in (
            client.read_recipe(spec_id=OPS, content_version=OCV),
            client.find_replay(replay_key="rpk_" + "1" * 32),
        ):
            with pytest.raises(LiveApisNotConfigured, match="DATASETS_FIRST_PARTY_PRINCIPAL"):
                await call

    assert calls.requests == []


@pytest.mark.parametrize("principal", [None, "", "  "])
async def test_live_routes_refuse_an_unset_live_principal_before_any_request(
    principal: str | None,
) -> None:
    calls = Calls(ok({}))
    auth = CountingAuth()

    async with make_client(calls, live_refresh_principal=principal, auth=auth) as client:
        for call in (
            client.refresh_frame(spec_id=SPEC, content_version=CV),
            client.render(component_id="cmp_1", revision=1, frame=FRAME),
        ):
            with pytest.raises(LiveApisNotConfigured, match="LIVE_REFRESH_PRINCIPAL"):
                await call
        with pytest.raises(LiveApisNotConfigured, match="LIVE_REFRESH_PRINCIPAL"):
            async with client.stream_render_data(component_id="cmp_1", revision=1, frame=FRAME):
                pass

    assert calls.requests == []
    assert auth.calls == 0


async def test_refresh_and_publish_reuse_the_invoker_id_token() -> None:
    calls = Calls(ok(RECIPE), ok({}))

    async def cloud_run_auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer header.payload.signature"}

    async with make_client(calls, auth=cloud_run_auth) as client:
        await client.read_recipe(spec_id=OPS, content_version=OCV)
        await client.render(component_id="cmp_1", revision=1, frame=FRAME)

    assert [request.headers["x-dfo-principal"] for request in calls.requests] == [
        DATASETS_PRINCIPAL,
        LIVE_PRINCIPAL,
    ]
    assert [request.headers[SERVICE_TOKEN_HEADER] for request in calls.requests] == [
        "header.payload.signature",
        "header.payload.signature",
    ]
    assert all(
        request.headers[TOKEN_HEADER] == "Bearer header.payload.signature"
        for request in calls.requests
    )


async def test_no_principal_value_reaches_an_error_message_or_repr() -> None:
    answers: list[tuple[httpx2.Response | Exception, Callable[[LiveApisClient], Any]]] = [
        (
            problem(403, "refresh_not_permitted"),
            lambda c: c.refresh_frame(spec_id=SPEC, content_version=CV),
        ),
        (
            problem(403, "publish_not_permitted"),
            lambda c: c.read_recipe(spec_id=OPS, content_version=OCV),
        ),
        (
            httpx2.ConnectError("refused"),
            lambda c: c.render(component_id="cmp_1", revision=1, frame=FRAME),
        ),
        (httpx2.Response(502, content=b"bad gateway"), lambda c: c.list_versions(spec_id=SPEC)),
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
        ok({"stored_intent": None}),
        httpx2.Response(200, content=b"x"),
    )
    auth = CountingAuth()

    async with make_client(calls, auth=auth, max_attempts=3) as client:
        await client.refresh_frame(spec_id=SPEC, content_version=CV)
        await client.read_component(component_id="cmp_1")
        async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
            pass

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
        ("cmp_1", "Bearer token-2", None),
        ("data", "Bearer token-3", LIVE_PRINCIPAL),
    ]


async def _failing_auth() -> Mapping[str, str]:
    raise ApisAuthError("metadata server answered 500")


async def _refresh(client: LiveApisClient) -> None:
    await client.refresh_frame(spec_id=SPEC, content_version=CV)


async def _stream(client: LiveApisClient) -> None:
    async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
        pass


@pytest.mark.parametrize("call", [_refresh, _stream], ids=["request", "stream"])
async def test_a_failed_mint_is_unreachable_and_sends_nothing(
    call: Callable[[LiveApisClient], Awaitable[None]],
) -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls, auth=_failing_auth, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await call(client)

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
        httpx2.Response(429, headers={"Retry-After": "30"}, text="slow down"),
        problem(429, "rate_limited", retryable=True),
        httpx2.Response(425, text="too early"),
        httpx2.Response(408, text="timeout"),
        problem(503, "service_unavailable", retryable=True),
    ],
    ids=["429-retry-after-unread", "429-problem", "425", "408", "503-problem"],
)
async def test_a_transient_answer_is_retried_after_the_jittered_backoff(
    answer: httpx2.Response,
) -> None:
    """A retryable 5xx, or a 408, 425 or 429 that can pass, is retried in place after
    the jittered backoff (up to 1 s here); a `Retry-After` it names is not read."""
    calls = Calls(answer, ok({"status": "current", "frame": FRAME.as_json()}))
    slept: list[float] = []

    async with make_client(calls, max_attempts=3, slept=slept) as client:
        result = await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert result == Current(FRAME)
    assert len(calls.requests) == 2
    assert len(slept) == 1
    assert 0 <= slept[0] <= 1.0


@pytest.mark.parametrize(
    "answer",
    [problem(409, "render_target_mismatch"), problem(500, "internal_error")],
    ids=["refusal-4xx", "non-retryable-5xx"],
)
async def test_a_refusal_that_repeats_is_not_retried(answer: httpx2.Response) -> None:
    calls = Calls(answer)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisError):
            await client.render(component_id="cmp_1", revision=1, frame=FRAME)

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
    calls = Calls(versions_page([]))

    async with make_client(calls) as client:
        await client.list_versions(spec_id="spec_x/../ops_y")

    assert calls.requests[0].url.raw_path == b"/api/datasets/spec_x%2F..%2Fops_y/versions"


async def test_native_render_refuses_a_version_the_selected_revision_does_not_draw() -> None:
    """A native component is read from its first-party drawing, under the live-refresh
    principal with the workload's service-token proof beside it."""
    component_id = "comp_" + "3" * 26
    dataset = "spec_" + "1" * 32
    held = "cv_" + "2" * 32
    current = "cv_" + "3" * 32
    calls = []

    async def auth() -> dict[str, str]:
        return {TOKEN_HEADER: "Bearer a.b.c"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        assert request.method == "GET"
        assert request.url.path == f"/internal/presentation/components/{component_id}/drawing"
        assert dict(request.url.params) == {"revision": "1"}
        assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
        assert request.headers[SERVICE_TOKEN_HEADER] == "a.b.c"
        body = {
            "id": component_id,
            "kind": "line",
            "revision": 1,
            "source": {"dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"}},
            "revisions": [{"version": held, "revision": 1}],
        }
        v2_contract.check_body("ComponentDrawing", body)
        return httpx2.Response(200, json=body)

    async with LiveApisClient(
        base_url="http://apis",
        native_components=True,
        live_refresh_principal=LIVE_PRINCIPAL,
        auth=auth,
        transport=StubTransport(reply, apis="http://apis"),
    ) as client:
        ref = await client.read_component(component_id=component_id, revision=1)
        with pytest.raises(LiveApisError) as raised:
            await client.render(
                component_id=component_id, revision=1, frame=FramePair(dataset, current)
            )
    assert ref.frame_ref == FramePair(dataset, held)
    assert raised.value.code == "render_target_mismatch"
    assert len(calls) == 2


async def test_a_native_component_read_without_the_live_principal_sends_nothing() -> None:
    calls = Calls()

    async with LiveApisClient(
        base_url="http://apis",
        native_components=True,
        transport=StubTransport(calls, apis="http://apis"),
    ) as client:
        with pytest.raises(LiveApisNotConfigured, match="LIVE_REFRESH_PRINCIPAL"):
            await client.read_component(component_id="comp_" + "3" * 26, revision=1)

    assert calls.requests == []


_ALIAS = "comp_" + "3" * 26
_CANONICAL = "comp_" + "4" * 26
_CANONICAL_DRAWING = f"/internal/presentation/components/{_CANONICAL}/drawing"


@pytest.mark.parametrize(
    ("location", "refused"),
    [
        (f"{_CANONICAL_DRAWING}?revision=2", None),
        (f"https://elsewhere.example{_CANONICAL_DRAWING}", "another origin"),
        (f"/v2/components/{_CANONICAL}", "no such drawing"),
        (_CANONICAL_DRAWING, "a second 308"),
    ],
    ids=["followed", "other-origin", "other-path", "second-redirect"],
)
async def test_a_component_drawing_follows_one_redirect_to_its_canonical_drawing(
    location: str, refused: str | None
) -> None:
    """An old alias's drawing answers 308 to its canonical component's. One 308 to a
    component drawing of the same origin is followed under the principal, its proof and
    the visitor's headers, and the read names the canonical component; any other is
    refused as `redirect_refused`."""
    calls: list[httpx2.Request] = []

    async def auth() -> dict[str, str]:
        return {TOKEN_HEADER: "Bearer a.b.c"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
        assert request.headers[SERVICE_TOKEN_HEADER] == "a.b.c"
        if len(calls) == 1 or refused == "a second 308":
            redirect = httpx2.Response(
                308, headers={"Location": location, "Cache-Control": "no-store"}
            )
            v2_contract.check_reply("GET", request.url.path, redirect)
            return redirect
        body = {"id": _CANONICAL, "kind": "line", "revision": 2}
        v2_contract.check_body("ComponentDrawing", body)
        return httpx2.Response(200, json=body)

    async with LiveApisClient(
        base_url="http://apis",
        native_components=True,
        live_refresh_principal=LIVE_PRINCIPAL,
        auth=auth,
        transport=StubTransport(reply, apis="http://apis"),
    ) as client:
        if refused is None:
            read = await client.read_component(component_id=_ALIAS, revision=1)
            assert read.body["id"] == _CANONICAL
            assert [(c.url.path, dict(c.url.params)) for c in calls] == [
                (f"/internal/presentation/components/{_ALIAS}/drawing", {"revision": "1"}),
                (_CANONICAL_DRAWING, {"revision": "2"}),
            ]
            return
        with pytest.raises(LiveApisError) as raised:
            await client.read_component(component_id=_ALIAS, revision=1)
    assert raised.value.code == "redirect_refused"
    assert refused in (raised.value.detail or "")
    assert len(calls) == (2 if refused == "a second 308" else 1)
