"""`common.live_apis`: each route's request and its parsing of answers and refusals."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx2
import pytest
from common import live_apis
from common.apis_auth import TOKEN_HEADER, ApisAuthError, AuthProvider
from common.live_apis import (
    FRAME_NOT_REFRESHABLE,
    PRINCIPAL_HEADER,
    PUBLISH_CONFLICT,
    RECIPE_NOT_FOUND,
    REFRESH_NOT_PERMITTED,
    RENDER_TARGET_MISMATCH,
    RENDERING_NOT_RECORDED,
    RESPONSE_INVALID,
    SPEC_NOT_FOUND,
    Current,
    DatasetVersion,
    FramePair,
    LiveApisClient,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    Moved,
    Pending,
    RecipeWritten,
    StatedScopeEntry,
    StatedScopeReading,
)

DATASETS_PRINCIPAL = "datasets-principal-7f3a"
LIVE_PRINCIPAL = "live-principal-91bc"
OPS = "ops_" + "a" * 16
OCV = "ocv_" + "b" * 16
SPEC = "spec_" + "c" * 16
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
        transport=httpx2.MockTransport(handler),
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


# put_recipe


async def test_put_recipe_sends_the_recipe_with_the_datasets_principal() -> None:
    calls = Calls(ok({"spec_id": OPS, "content_version": OCV, "created": True}))

    async with make_client(calls) as client:
        written = await client.put_recipe(spec_id=OPS, content_version=OCV, recipe=RECIPE)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("PUT", f"/api/datasets/frames/{OPS}/{OCV}/recipe")
    assert request.headers[PRINCIPAL_HEADER] == DATASETS_PRINCIPAL
    assert body_of(request) == RECIPE
    assert written == RecipeWritten(frame=FramePair(OPS, OCV), created=True)


@pytest.mark.parametrize(
    ("constraint_id"),
    [
        "recipe_requires_matching_normal_form_hash",
        "recipe_requires_matching_replay_key",
        "replay_key_requires_one_frame",
    ],
)
async def test_put_recipe_conflict_carries_its_constraint(constraint_id: str) -> None:
    calls = Calls(problem(409, PUBLISH_CONFLICT, constraint_id=constraint_id))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.put_recipe(spec_id=OPS, content_version=OCV, recipe=RECIPE)

    assert (raised.value.status, raised.value.code) == (409, PUBLISH_CONFLICT)
    assert raised.value.constraint_id == constraint_id


async def test_put_recipe_for_an_unpublished_frame_raises_snapshot_not_found() -> None:
    calls = Calls(problem(404, "snapshot_not_found"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.put_recipe(spec_id=OPS, content_version=OCV, recipe=RECIPE)

    assert raised.value.code == "snapshot_not_found"


async def test_put_recipe_answer_without_created_is_invalid() -> None:
    calls = Calls(ok({"spec_id": OPS, "content_version": OCV}))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.put_recipe(spec_id=OPS, content_version=OCV, recipe=RECIPE)

    assert raised.value.code == RESPONSE_INVALID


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


# read_stat_var_count


def _stat_var_column(**distinct: object) -> dict[str, object]:
    return {"name": "stat_var", "kind": "grain", "droppable": False, **distinct}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (ok({"output_options": {"columns": [_stat_var_column(distinct=3)]}}), 3),
        (ok({"output_options": {"columns": [_stat_var_column()]}}), None),
        (ok({"output_options": {"columns": []}}), None),
        (ok({"content_version": "cv_1"}), None),
        (problem(404, "snapshot_not_found"), None),
        (problem(404, SPEC_NOT_FOUND), None),
        (problem(410, "snapshot_revoked"), None),
        (problem(410, "artifact_expired"), None),
    ],
    ids=[
        "stated",
        "no-distinct",
        "no-stat-var-column",
        "no-output-options",
        "snapshot-not-found",
        "spec-not-found",
        "revoked",
        "expired",
    ],
)
async def test_read_stat_var_count_reads_the_snapshots_stat_var_column(
    answer: httpx2.Response, expected: int | None
) -> None:
    calls = Calls(answer)

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        count = await client.read_stat_var_count(spec_id=SPEC, content_version="cv_1")

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("GET", f"/api/datasets/{SPEC}/cv_1")
    assert PRINCIPAL_HEADER not in request.headers
    assert count == expected


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (ok({"output_options": {"columns": [_stat_var_column(distinct="3")]}}), RESPONSE_INVALID),
        (ok({"output_options": {"columns": "stat_var"}}), RESPONSE_INVALID),
        (problem(503, "service_unavailable", retryable=True), "service_unavailable"),
    ],
    ids=["distinct-not-a-count", "columns-not-a-list", "unavailable"],
)
async def test_read_stat_var_count_raises_for_any_other_answer(
    answer: httpx2.Response, code: str
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_stat_var_count(spec_id=SPEC, content_version="cv_1")

    assert raised.value.code == code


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


@pytest.mark.parametrize(
    ("status", "code"), [(409, "identity_quarantined"), (400, "request_invalid")]
)
async def test_list_versions_raises_every_other_refusal(status: int, code: str) -> None:
    calls = Calls(problem(status, code))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.list_versions(spec_id=SPEC)

    assert (raised.value.status, raised.value.code) == (status, code)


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


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (403, REFRESH_NOT_PERMITTED),
        (422, FRAME_NOT_REFRESHABLE),
        (422, RENDERING_NOT_RECORDED),
        (404, "snapshot_not_found"),
        (404, "spec_not_found"),
    ],
)
async def test_refresh_frame_raises_each_registered_refusal(status: int, code: str) -> None:
    calls = Calls(problem(status, code))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert (raised.value.status, raised.value.code) == (status, code)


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


@pytest.mark.parametrize(
    ("status", "code"), [(409, RENDER_TARGET_MISMATCH), (403, REFRESH_NOT_PERMITTED)]
)
async def test_render_raises_each_registered_refusal(status: int, code: str) -> None:
    calls = Calls(problem(status, code))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.render(component_id="cmp_1", revision=3, frame=FRAME)

    assert (raised.value.status, raised.value.code) == (status, code)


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


async def test_read_stated_scopes_raises_a_refusal() -> None:
    calls = Calls(problem(400, "request_invalid"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_stated_scopes(texts=["x" * 2001])

    assert (raised.value.status, raised.value.code) == (400, "request_invalid")


# read_entity_options


@pytest.mark.parametrize(
    ("window", "coverage"),
    [
        ({"kind": "range", "start_year": 2015, "end_year": 2023}, True),
        ({"kind": "all"}, False),
        ({"kind": "latest"}, False),
    ],
    ids=["range", "all", "latest"],
)
async def test_read_entity_options_posts_the_identity_and_role_and_reads_each_place(
    window: dict[str, Any], coverage: bool
) -> None:
    """Coverage is asked for under a range alone. A place whose coverage
    holds no data in the window is left out, and one listed with no coverage
    is kept."""
    identity = {
        "stat_var": "dcid:Aid",
        "entities": {"destination": ["country/KEN"]},
        "requested_window": window,
    }
    answer = {
        "options": {
            "items": [
                {"value": {"ref": {"ref": "country/KEN", "label": "Kenya"}}},
                {"value": {"ref": {"ref": "country/UGA"}}, "coverage": None},
                {"value": {"text": "no ref"}},
                {
                    "value": {"ref": {"ref": "country/TZA", "label": "Tanzania"}},
                    "coverage": {"kind": "exact", "has_data": False, "observation_count": 0},
                },
                {
                    "value": {"ref": {"ref": "country/RWA", "label": "Rwanda"}},
                    "coverage": {"kind": "exact", "has_data": True, "observation_count": 9},
                },
            ],
            "truncated": True,
        }
    }
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        listed = await client.read_entity_options(identity=identity, role="destination")

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/api/search/options")
    assert body_of(request) == {
        "schema_version": 1,
        "identity": identity,
        "for": {"role": "destination", "scope": "peers"},
        "include_coverage": coverage,
    }
    assert listed == (
        (("country/KEN", "Kenya"), ("country/UGA", "country/UGA"), ("country/RWA", "Rwanda")),
        True,
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"value": "country/KEN"},
        {"value": {"ref": "country/KEN"}},
        "country/KEN",
        {"value": {"ref": {"ref": "country/TZA", "label": 7}}},
    ],
    ids=["value-text", "ref-text", "item-text", "label-number"],
)
async def test_read_entity_options_leaves_out_an_item_outside_the_contract(
    bad: object, caplog: pytest.LogCaptureFixture
) -> None:
    """One bad item leaves the rest of the list readable, and is logged."""
    answer = {
        "options": {
            "items": [bad, {"value": {"ref": {"ref": "country/KEN", "label": "Kenya"}}}],
            "truncated": False,
        }
    }
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with caplog.at_level("WARNING"):
            listed = await client.read_entity_options(identity={}, role="destination")

    assert listed == ((("country/KEN", "Kenya"),), False)
    assert [r.name for r in caplog.records if r.levelname == "WARNING"] == ["common.live_apis"]


@pytest.mark.parametrize(
    "answer",
    [{"options": {}}, {"items": []}, {"options": {"items": "country/KEN"}}],
    ids=["no-items", "no-options", "items-text"],
)
async def test_read_entity_options_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_entity_options(identity={}, role="destination")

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
    calls = Calls(problem(409, RENDER_TARGET_MISMATCH))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
                pytest.fail("a refused stream must not open")

    assert (raised.value.status, raised.value.code) == (409, RENDER_TARGET_MISMATCH)


async def test_stream_render_data_transport_failure_is_unreachable() -> None:
    calls = Calls(httpx2.ConnectError("refused"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisTransportError):
            async with client.stream_render_data(component_id="cmp_1", revision=3, frame=FRAME):
                pytest.fail("an unreachable stream must not open")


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


async def test_read_component_not_found_raises() -> None:
    calls = Calls(problem(404, "not_found"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.read_component(component_id="cmp_1", revision=9)

    assert raised.value.code == "not_found"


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
            client.put_recipe(spec_id=OPS, content_version=OCV, recipe=RECIPE),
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


async def test_the_two_principals_are_not_interchangeable() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls, live_refresh_principal=None) as client:
        with pytest.raises(LiveApisNotConfigured):
            await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert calls.requests == []


async def test_no_principal_value_reaches_an_error_message_or_repr() -> None:
    answers: list[tuple[httpx2.Response | Exception, Callable[[LiveApisClient], Any]]] = [
        (
            problem(403, REFRESH_NOT_PERMITTED),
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


async def test_a_retryable_5xx_is_retried_until_it_succeeds() -> None:
    calls = Calls(
        problem(503, "service_unavailable", retryable=True),
        ok({"status": "current", "frame": FRAME.as_json()}),
    )

    async with make_client(calls, max_attempts=3) as client:
        result = await client.refresh_frame(spec_id=SPEC, content_version=CV)

    assert result == Current(FRAME)
    assert len(calls.requests) == 2


@pytest.mark.parametrize(
    "answer",
    [
        httpx2.Response(429, headers={"Retry-After": "30"}, text="slow down"),
        problem(429, "rate_limited", retryable=True),
        httpx2.Response(425, text="too early"),
        httpx2.Response(408, text="timeout"),
    ],
    ids=["429-retry-after-unread", "429-problem", "425", "408"],
)
async def test_a_transient_4xx_is_retried_after_the_jittered_backoff(
    answer: httpx2.Response,
) -> None:
    """A 408, 425 or 429 that can pass is retried in place, as a 5xx is, after the
    jittered backoff (up to 1 s here); a `Retry-After` it names is not read."""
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
    [problem(409, RENDER_TARGET_MISMATCH), problem(500, "internal_error")],
    ids=["refusal-4xx", "non-retryable-5xx"],
)
async def test_a_refusal_that_repeats_is_not_retried(answer: httpx2.Response) -> None:
    calls = Calls(answer)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisError):
            await client.render(component_id="cmp_1", revision=1, frame=FRAME)

    assert len(calls.requests) == 1


async def test_an_unparsed_5xx_is_retryable_and_carries_no_code() -> None:
    calls = Calls(httpx2.Response(502, content=b"bad gateway"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await client.list_versions(spec_id=SPEC)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (502, None, True)


async def test_an_id_cannot_alter_the_route() -> None:
    calls = Calls(versions_page([]))

    async with make_client(calls) as client:
        await client.list_versions(spec_id="spec_x/../ops_y")

    assert calls.requests[0].url.raw_path == b"/api/datasets/spec_x%2F..%2Fops_y/versions"
