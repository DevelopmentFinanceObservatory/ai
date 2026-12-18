"""`get_data` through dfo-apis' `/v2` version routes (`data_mcp.get_data.version_path`),
with `GET_DATA_READS_V2_VERSIONS` on. The v1 mint path these tests leave is
`test_tool.py`'s."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from data_mcp.definitions.holder import set_store
from data_mcp.frames.register import MaterialisationOutcome
from data_mcp.get_data import mint, version_path
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data.manifest import Manifest
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame, frame_sha256
from fastmcp import Client
from testkit.clock import FakeClock
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.get_data_tool import (
    _call_get_data,
    _manifest_response,
    _stored_definition,
    _StubStore,
    mint_pair,
)
from ..support.upstream_client import _client, _problem_body, text_of

_DATASET = "spec_" + "a" * 32
_OLD_ID = "spec_" + "b" * 32
_CV = "cv_" + "c" * 32
_JOB = "job_01JQ3Z5Y8K9M2N4P6R8T0V2X4Z"
_VERSIONS = f"/v2/datasets/{_DATASET}/versions"
_ROWS = f"{_VERSIONS}/{_CV}/data"
_SIGNED_URL = "https://storage.test/working/canonical.parquet?ttl=300"

_PARQUET = frame_to_parquet_bytes(
    Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Test",
                "observationAbout": place,
                "time_period": "2023",
                "value": value,
            }
            for place, value in (("country/KEN", 1.5), ("country/UGA", 2.5))
        ],
    )
)


def _facts(**overrides: Any) -> dict[str, Any]:
    """The facts route 8 serves for the stored version of `_DATASET`."""
    return {
        "id": _CV,
        "dataset": _DATASET,
        "built_at": "2026-12-14T10:00:00Z",
        "sentence": "Aid to Kenya and Uganda in 2023.",
        "rows_sha256": frame_sha256(frame_from_verified_parquet_bytes(_PARQUET)),
        "coverage": {"places": 2, "from": 2023, "to": 2023, "series": 2, "rows": 2},
        "series": [],
        "series_total": 2,
        "citation": [{"source": "OECD DAC2a", "level": "official", "licence": "CC-BY-4.0"}],
        "warnings": [
            {"code": "not_kept", "severity": "info", "detail": "This version is not kept."}
        ],
        "trace": {"release": "r1"},
        "files": {
            "parquet": {
                "href": f"{_ROWS}?format=parquet",
                "sha256": hashlib.sha256(_PARQUET).hexdigest(),
                "state": "stored",
            }
        },
        **overrides,
    }


def _problem(status: int, code: str, action: str, **extra: Any) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "action": action, "status": status, "detail": "because", **extra},
        headers={"Content-Type": "application/problem+json"},
    )


@pytest.fixture(autouse=True)
def _reads_v2_versions(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("GET_DATA_READS_V2_VERSIONS", "true")
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        httpx2.MockTransport(
            lambda request: (
                httpx2.Response(200, content=_PARQUET)
                if str(request.url) == _SIGNED_URL
                else httpx2.Response(404)
            )
        ),
    )
    yield


@pytest.fixture
def frame_store() -> InMemoryMaterialisationStore:
    store = InMemoryMaterialisationStore()
    set_frame_store(store)
    return store


class _Apis:
    """A counting fake of dfo-apis' `/v2` routes: every request it answers is an API
    call. `answers` maps `(method, path)` to the responses it gives in turn."""

    def __init__(
        self, answers: dict[tuple[str, str], list[httpx2.Response]], on_call: Callable[[], None]
    ) -> None:
        self.answers = answers
        self.calls: list[httpx2.Request] = []
        self.on_call = on_call

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(request)
        self.on_call()
        queue = self.answers.get((request.method, request.url.path))
        if not queue:
            raise AssertionError(f"unexpected call {request.method} {request.url}")
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def routes(self) -> list[str]:
        return [f"{request.method} {request.url.path}" for request in self.calls]


def _apis(
    answers: dict[tuple[str, str], list[httpx2.Response]],
    on_call: Callable[[], None] = lambda: None,
) -> _Apis:
    return _Apis(answers, on_call)


_STORED_FILE = {("GET", _ROWS): [httpx2.Response(302, headers={"Location": _SIGNED_URL})]}


@pytest.mark.parametrize(
    ("asked", "routes"),
    [
        (_DATASET, [f"POST {_VERSIONS}", f"GET {_ROWS}"]),
        # An identity version 1 id dfo-apis maps answers 308 to its version 2 dataset.
        (_OLD_ID, [f"POST /v2/datasets/{_OLD_ID}/versions", f"POST {_VERSIONS}", f"GET {_ROWS}"]),
    ],
)
async def test_a_stored_version_is_one_tool_call_and_two_api_calls(
    frame_store: InMemoryMaterialisationStore, asked: str, routes: list[str]
) -> None:
    apis = _apis(
        {
            ("POST", f"/v2/datasets/{_OLD_ID}/versions"): [
                httpx2.Response(308, headers={"Location": _VERSIONS})
            ],
            ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
            **_STORED_FILE,
        }
    )
    definitions = _StubStore(None)

    result = await _call_get_data(apis, definitions, {"spec_id": asked})

    assert result.is_error is False, result.structured_content
    assert apis.routes() == routes
    version_request = apis.calls[-2]
    assert json.loads(version_request.content) == {}
    assert version_request.headers["Prefer"].startswith("wait=")
    assert "format" not in version_request.url.params
    assert apis.calls[-1].url.params["format"] == "parquet"
    assert definitions.get_calls == []
    pair = {"spec_id": _DATASET, "content_version": _CV}
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == pair
    assert result.structured_content["role_keys"] == ["observationAbout"]
    assert "Aid to Kenya and Uganda in 2023." in text_of(result)
    held = await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV))
    assert held is not None


async def test_the_registered_tool_reads_a_stored_version_in_two_api_calls_as_a_manifest(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """The step 4 check through data-mcp's tool registry, the server Studio's executor
    calls in process: one `get_data` call on a stored version makes two dfo-apis calls,
    and its structured content is the v1 result shape with the version's facts mapped
    into the manifest."""
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    async with _client(apis) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            set_store(_StubStore(None))
            assert "get_data" in {tool.name for tool in await client.list_tools()}
            result = await client.call_tool("get_data", {"spec_id": _DATASET}, raise_on_error=False)

    assert result.is_error is False, result.structured_content
    assert len(apis.calls) == 2
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}"]
    structured = result.structured_content
    assert structured is not None
    Manifest.model_validate(structured)
    assert structured["definition"]["spec_id"] == _DATASET
    assert structured["content_version"] == _CV
    assert structured["coverage"] == {
        "rows": 2,
        "dimensions": [
            {"label": "observationAbout", "count": 2, "axis": None, "noun": None},
            {"label": "years", "count": 1, "axis": None, "noun": None},
        ],
        "window": {"start_year": 2023, "end_year": 2023},
    }
    assert structured["citation"] == {
        "text": "OECD DAC2a",
        "sources": [
            {
                "ref": "OECD DAC2a",
                "label": "OECD DAC2a",
                "processing_level": "official",
                "license": "CC-BY-4.0",
            }
        ],
    }
    assert [
        (warning["code"], warning["severity"], warning["message"])
        for warning in structured["warnings"]
    ] == [("not_kept", "info", "This version is not kept.")]
    assert structured["trace"] == {"release": "r1"}
    assert structured["artifacts"] == []
    assert structured["frame_ref"] == {"spec_id": _DATASET, "content_version": _CV}
    assert structured["stat_var_count"] == 1
    assert structured["summed_stat_var_count"] is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"place_types": True},
        {"without_party_totals": True},
        {"stat_vars": "sum"},
    ],
    ids=["place_types", "without_party_totals", "sum"],
)
async def test_a_call_the_version_facts_cannot_answer_stays_on_v1(
    arguments: dict[str, object],
) -> None:
    """A call asking for what a `/v2` version does not carry, place types among them,
    mints through `/api/datasets` with the setting on, so no `/v2` route is called."""
    seen: list[str] = []

    def v1_only(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        return httpx2.Response(503, json={"code": "unavailable"})

    await _call_get_data(v1_only, _StubStore(None), {"spec_id": _DATASET, **arguments})

    assert seen
    assert not [path for path in seen if path.startswith("/v2/")]


async def test_a_version_built_by_a_job_is_followed_to_its_file(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    applied = {"Preference-Applied": "wait=20"}
    apis = _apis(
        {
            ("POST", _VERSIONS): [
                httpx2.Response(
                    202,
                    json={"id": _JOB, "status": "queued"},
                    headers={"Location": f"/v2/jobs/{_JOB}"},
                )
            ],
            ("GET", f"/v2/jobs/{_JOB}"): [
                httpx2.Response(200, json={"id": _JOB, "status": "running"}, headers=applied),
                httpx2.Response(
                    200,
                    json={
                        "id": _JOB,
                        "status": "succeeded",
                        "dataset": _DATASET,
                        "result": {"version": _CV, "href": f"{_VERSIONS}/{_CV}"},
                    },
                    headers=applied,
                ),
            ],
            ("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=_facts())],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is False, result.structured_content
    assert apis.routes() == [
        f"POST {_VERSIONS}",
        f"GET /v2/jobs/{_JOB}",
        f"GET /v2/jobs/{_JOB}",
        f"GET {_VERSIONS}/{_CV}",
        f"GET {_ROWS}",
    ]
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == {"spec_id": _DATASET, "content_version": _CV}


async def test_a_job_outlasting_the_deadline_refuses_still_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)

    def spend_the_deadline() -> None:
        # Each answer leaves only the post-mint reserve of the 165 s deadline.
        clock.now = 165.0 - 30.0

    apis = _apis(
        {("POST", _VERSIONS): [httpx2.Response(202, json={"id": _JOB, "status": "running"})]},
        on_call=spend_the_deadline,
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "operation_still_processing"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["operation_id"] == _JOB
    assert apis.routes() == [f"POST {_VERSIONS}"]


_FAILED_JOB = {
    ("POST", _VERSIONS): [httpx2.Response(202, json={"id": _JOB, "status": "queued"})],
    ("GET", f"/v2/jobs/{_JOB}"): [
        httpx2.Response(
            200,
            json={
                "id": _JOB,
                "status": "failed",
                "problem": {"code": "build_failed", "action": "stop", "status": 500},
            },
            headers={"Preference-Applied": "wait=1"},
        )
    ],
}


@pytest.mark.parametrize(
    ("answers", "code", "retry_mode", "fix"),
    [
        pytest.param(
            {("POST", _VERSIONS): [_problem(503, "capacity_exhausted", "retry", retry_after=7)]},
            "service_unavailable",
            "retry_after_delay",
            {"service": "dfo-apis"},
            id="retry",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem(422, "too_many_rows", "fix")]},
            "upstream_error",
            "do_not_retry",
            {"detail": "because"},
            id="fix",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
                ("GET", _ROWS): [_problem(410, "version_expired", "stop")],
            },
            "upstream_error",
            "do_not_retry",
            {"detail": "because"},
            id="stop_on_the_rows_route",
        ),
        pytest.param(
            _FAILED_JOB,
            "upstream_error",
            "do_not_retry",
            {"kind": "service_failure"},
            id="failed_job",
        ),
    ],
)
async def test_a_problem_maps_by_its_action_onto_a_get_data_refusal(
    answers: dict[tuple[str, str], list[httpx2.Response]],
    code: str,
    retry_mode: str,
    fix: dict[str, Any],
) -> None:
    result = await _call_get_data(_apis(answers), _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert (refusal["code"], refusal["retry_mode"]) == (code, retry_mode)
    assert fix.items() <= refusal["fix"].items()
    if code == "service_unavailable":
        assert refusal["retry_after_s"] == 7


async def test_a_file_whose_rows_differ_from_the_version_is_refused(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    apis = _apis(
        {
            ("POST", _VERSIONS): [httpx2.Response(200, json=_facts(rows_sha256="0" * 64))],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV)) is None


@pytest.mark.parametrize(
    ("code", "held"),
    [
        ("dataset_unknown", True),
        ("not_found", True),
        ("dataset_not_carried_over", True),
        ("dataset_unknown", False),
    ],
    ids=["dataset_unknown", "not_found", "dataset_not_carried_over", "empty_store"],
)
async def test_an_id_only_the_definition_store_holds_mints_through_v1(
    monkeypatch: pytest.MonkeyPatch, code: str, held: bool
) -> None:
    """dfo-apis holds no dataset under an id ai's definition store holds, so the version
    read gives way to the v1 mint, which sends the stored identity as the `definition`
    sidecar and dfo-apis registers it again. With the store empty too, the mint's
    `spec_not_found` refuses `definition_not_held`."""

    async def registered(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="registered", attempts=0, frame_ref=mint_pair(manifest)
        )

    async def no_description(**_: Any) -> None:
        return None

    monkeypatch.setattr(mint, "materialise_and_register", registered)
    monkeypatch.setattr(mint, "fetch_version_description", no_description)
    stored = _stored_definition()
    minted: list[dict[str, Any]] = []

    def apis(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == f"/v2/datasets/{stored.spec_id}/versions":
            return _problem(404, code, "fix")
        if request.url.path == "/api/datasets":
            minted.append(json.loads(request.content))
            if not held:
                return httpx2.Response(
                    404, content=_problem_body(code="spec_not_found", retryable=False)
                )
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call {request.method} {request.url}")

    result = await _call_get_data(
        apis, _StubStore(stored if held else None), {"spec_id": stored.spec_id}
    )

    assert len(minted) == 1
    assert result.structured_content is not None
    if not held:
        assert result.is_error is True
        assert result.structured_content["code"] == "definition_not_held"
        assert "definition" not in minted[0]["input"]
        return
    assert result.is_error is False, result.structured_content
    assert minted[0]["input"]["definition"]["identity"] == json.loads(stored.canonical_bytes)
    assert result.structured_content["frame_ref"]["spec_id"] == stored.spec_id


_QUEUED = httpx2.Response(202, json={"id": _JOB, "status": "queued"})
_SUCCEEDED = httpx2.Response(
    200,
    json={"id": _JOB, "status": "succeeded", "dataset": _DATASET, "result": {"version": _CV}},
    headers={"Preference-Applied": "wait=1"},
)


@pytest.mark.parametrize(
    ("answers", "code"),
    [
        pytest.param(
            {
                ("POST", _VERSIONS): [_QUEUED],
                ("GET", f"/v2/jobs/{_JOB}"): [_problem(404, "not_found", "stop")],
            },
            "not_found",
            id="job_route",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [_QUEUED],
                ("GET", f"/v2/jobs/{_JOB}"): [
                    httpx2.Response(
                        200,
                        json={
                            "id": _JOB,
                            "status": "failed",
                            "problem": {"code": "dataset_unknown", "action": "fix", "status": 404},
                        },
                        headers={"Preference-Applied": "wait=1"},
                    )
                ],
            },
            "dataset_unknown",
            id="failed_job",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [_QUEUED],
                ("GET", f"/v2/jobs/{_JOB}"): [_SUCCEEDED],
                ("GET", f"{_VERSIONS}/{_CV}"): [_problem(404, "not_found", "stop")],
            },
            "not_found",
            id="version_route",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
                ("GET", _ROWS): [_problem(404, "not_found", "stop")],
            },
            "not_found",
            id="rows_route",
        ),
    ],
)
async def test_a_not_held_code_after_the_version_request_refuses_with_its_own_code(
    answers: dict[tuple[str, str], list[httpx2.Response]], code: str
) -> None:
    """Only the version request's answer says dfo-apis holds no dataset under the id. The
    same code from the job, version or rows route, an unmounted job route among them,
    refuses with that code and mints nothing through `/api/datasets`."""
    apis = _apis({**answers, ("POST", "/api/datasets"): [httpx2.Response(500)]})

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert refusal["code"] == "upstream_error", refusal
    assert refusal["upstream_code"] == code
    assert "POST /api/datasets" not in apis.routes()


async def test_a_version_read_leaving_the_mint_too_little_time_refuses_on_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version request that answers `dataset_unknown` once less than the mint's
    pre-mint reserve (50 s of the 165 s deadline) is left refuses retryably before any
    of the mint's work, the definition store read among it."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)

    def spend_the_deadline() -> None:
        clock.now = 165.0 - 40.0

    apis = _apis(
        {
            ("POST", _VERSIONS): [_problem(404, "dataset_unknown", "fix")],
            ("POST", "/api/datasets"): [httpx2.Response(500)],
        },
        on_call=spend_the_deadline,
    )

    definitions = _StubStore(None)

    result = await _call_get_data(apis, definitions, {"spec_id": _DATASET})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert apis.routes() == [f"POST {_VERSIONS}"]
    assert definitions.get_calls == []


async def test_a_second_read_of_a_held_version_requests_no_file(
    monkeypatch: pytest.MonkeyPatch, frame_store: InMemoryMaterialisationStore
) -> None:
    """The second read of a version whose frame is held asks dfo-apis for the version
    again, which names the latest, and requests no file: neither the rows route nor the
    storage GET. Its result is the first read's."""
    stored_gets: list[httpx2.Request] = []

    def storage(request: httpx2.Request) -> httpx2.Response:
        stored_gets.append(request)
        return httpx2.Response(200, content=_PARQUET)

    monkeypatch.setattr(version_path, "storage_transport", httpx2.MockTransport(storage))
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    # One session: the server's lifespan closes the frame store when it ends.
    async with _client(apis) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            set_store(_StubStore(None))
            first, second = [
                await client.call_tool("get_data", {"spec_id": _DATASET}, raise_on_error=False)
                for _ in range(2)
            ]

    assert first.is_error is False, first.structured_content
    assert second.is_error is False, second.structured_content
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}", f"POST {_VERSIONS}"]
    assert len(stored_gets) == 1
    assert second.structured_content == first.structured_content


async def test_a_version_read_writes_its_mint_record(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is False, result.structured_content
    pair = FrameRef(spec_id=_DATASET, content_version=_CV)
    assert await frame_store.get_mint_record(pair) == MintRecord(
        frame=pair, dataset=pair, options=dict(DEFAULT_MINT_OPTIONS), stat_var_count=1
    )
