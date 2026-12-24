"""`get_data` through dfo-apis' `/v2` version routes (`data_mcp.get_data.version_path`):
a foreground read, a background version request, a recorded root read again, and the
refusal of a call asking for a derived dataset."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import logging
from collections.abc import Callable, Iterator
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import FrameNotNamed
from common.materialisation.stores.holder import frame_mint_record
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import DIGEST_LIST_LINES_META_KEY, MINT_ADMISSION_META_KEY
from common.service.call_limit import CallDeadline
from common.service.row_budget import row_budget
from data_mcp.definitions.holder import set_store
from data_mcp.export.tool import ExportFrameRef, download_data
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data import version_path
from data_mcp.get_data.admission import (
    BACKGROUND_MINT_SPAN_ATTRIBUTE,
    BACKGROUND_OUTCOME_KEY,
    background_outcome,
)
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame, frame_sha256
from fastmcp import Client
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit import identity_v2
from testkit.clock import FakeClock
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, contract, dataset, problem, problem_response

from ..support.get_data_tool import _BACKGROUND_META, _as_the_harness, _call_get_data, _StubStore
from ..support.upstream_client import _client, _settings, text_of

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


def _ref(dataset: str) -> dict[str, str]:
    """The `DatasetRef` version facts and jobs name `dataset` by."""
    return {"id": dataset, "href": f"/v2/datasets/{dataset}"}


def _facts(**overrides: Any) -> dict[str, Any]:
    """The facts route 8 serves for the stored version of `_DATASET`, held to the
    contract's `VersionFacts`."""
    facts = {
        "id": _CV,
        "dataset": _ref(_DATASET),
        "built_at": "2026-12-14T10:00:00Z",
        "facts_format": 1,
        "cite_as": f"https://data.example/v/{_CV}",
        "sentence": "Aid to Kenya and Uganda in 2023.",
        "rows_sha256": frame_sha256(frame_from_verified_parquet_bytes(_PARQUET)),
        "coverage": {"places": 2, "from": 2023, "to": 2023, "series": 2, "rows": 2},
        "series": [],
        "series_total": 2,
        "citation": [{"source": "OECD DAC2a", "level": "official", "licence": "CC-BY-4.0"}],
        "warnings": [
            {"code": "not_kept", "severity": "info", "detail": "This version is not kept."}
        ],
        "trace": {"release": "e" * 64, "sources": [], "facets": []},
        "files": {
            "parquet": {
                "href": f"{_ROWS}?format=parquet",
                "bytes": len(_PARQUET),
                "sha256": hashlib.sha256(_PARQUET).hexdigest(),
                "state": "stored",
            }
        },
        "retention": "temporary",
        "expires_at": "2026-12-21T10:00:00Z",
        **overrides,
    }
    check_body("VersionFacts", facts)
    return facts


_RESULT = {"kind": "version", "version": _CV, "href": f"{_VERSIONS}/{_CV}", "files": {}}


def _job(status: str, *, done: bool | None = None, **members: Any) -> dict[str, Any]:
    """A build job of `status` on `_DATASET`, held to the contract's `Job`. `done` is
    the status's own unless stated, as it must be for a status the contract does not list."""
    job = {
        "id": _JOB,
        "kind": "build",
        "status": status,
        "done": status in ("succeeded", "failed") if done is None else done,
        "dataset": _ref(_DATASET),
        "progress": {"rows_written": 0, "rows_estimated": None},
        "created_at": "2026-12-14T10:00:00Z",
        **members,
    }
    check_body("Job", job)
    return job


def _accepted(job: dict[str, Any], *, retry_after: int = 1) -> httpx2.Response:
    """Route 8's 202, which links the build `job`."""
    return httpx2.Response(
        202,
        json=job,
        headers={"Location": f"/v2/jobs/{_JOB}", "Retry-After": str(retry_after)},
    )


def _built(facts: dict[str, Any]) -> httpx2.Response:
    """Route 8's 201, which links the version of `facts` it built."""
    location = f"{facts['dataset']['href']}/versions/{facts['id']}"
    return httpx2.Response(201, json=facts, headers={"Location": location})


def _problem(code: str, **extra: Any) -> httpx2.Response:
    return problem_response(code, detail="because", **extra)


@pytest.fixture(autouse=True)
def _stored_file(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: (
                httpx2.Response(200, content=_PARQUET)
                if str(request.url) == _SIGNED_URL
                else httpx2.Response(404)
            ),
            apis=None,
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
    ("arguments", "routes"),
    [
        ({"spec_id": _DATASET}, [f"POST {_VERSIONS}", f"GET {_ROWS}"]),
        # A scope that sets no member asks for the dataset as it stands.
        ({"spec_id": _DATASET, "scope": {}}, [f"POST {_VERSIONS}", f"GET {_ROWS}"]),
        # An identity version 1 id dfo-apis maps answers 308 to its version 2 dataset.
        (
            {"spec_id": _OLD_ID},
            [f"POST /v2/datasets/{_OLD_ID}/versions", f"POST {_VERSIONS}", f"GET {_ROWS}"],
        ),
    ],
)
async def test_a_stored_version_is_one_tool_call_and_two_api_calls(
    frame_store: InMemoryMaterialisationStore, arguments: dict[str, object], routes: list[str]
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

    result = await _call_get_data(apis, definitions, arguments)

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


@pytest.mark.parametrize("form", ["parquet_only", "named_parquet", "named_parquet_pending"])
async def test_the_canonical_file_is_the_one_the_facts_list(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """Facts that list `files.frame` hold the canonical rows there, and `parquet` is
    then a file with names, pending until written. A download stays `parquet`."""
    # The copied contract may lack the entry.
    files = contract()["components"]["schemas"]["Files"]["properties"]
    monkeypatch.setitem(files, "frame", {"$ref": "#/components/schemas/FileDigest"})
    facts = _facts()
    canonical = facts["files"]["parquet"]
    if form != "parquet_only":
        named: dict[str, Any] = {"href": f"{_ROWS}?format=parquet", "state": "pending"}
        if form == "named_parquet":
            named |= {"bytes": 9, "sha256": "a" * 64, "state": "stored"}
        facts["files"] = {
            "frame": {**canonical, "href": f"{_ROWS}?format=frame"},
            "parquet": named,
        }
        check_body("VersionFacts", facts)
    apis = _apis(
        {
            ("POST", _VERSIONS): [httpx2.Response(200, json=facts)],
            ("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=facts)],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is False, result.structured_content
    expected = "parquet" if form == "parquet_only" else "frame"
    assert apis.calls[-1].url.params["format"] == expected
    assert await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV)) is not None

    if form != "named_parquet_pending":
        client_holder.set_client(_client(apis))
        pair = ExportFrameRef(spec_id=_DATASET, content_version=_CV)
        linked = await download_data(frame_ref=pair, format="parquet")
        assert linked.structured_content is not None, str(linked.content)
        assert linked.structured_content["url"].endswith(f"{_ROWS}?format=parquet")
        assert ("no _label columns" in str(linked.content)) == (form == "parquet_only")


async def test_the_registered_tool_reads_a_stored_version_in_two_api_calls(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """Through data-mcp's tool registry, the server Studio's executor calls in process,
    one `get_data` call on a stored version makes two dfo-apis calls, and its structured
    content is the version result: the facts as `version`, the frame's pair, role keys
    and StatVar count."""
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    async with _client(apis) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            set_store(_StubStore(None))
            assert "get_data" in {tool.name for tool in await client.list_tools()}
            result = await client.call_tool("get_data", {"spec_id": _DATASET}, raise_on_error=False)

    assert result.is_error is False, result.structured_content
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}"]
    assert result.structured_content == {
        "version": _facts(),
        "frame_ref": {"spec_id": _DATASET, "content_version": _CV},
        "role_keys": ["observationAbout"],
        "stat_var_count": 1,
        "entity_labels": {},
    }


@pytest.mark.parametrize(
    ("waiting", "ended"),
    [
        (_job("running"), _job("succeeded", result=_RESULT)),
        # A status the client does not list is read by `done`: waited on, then followed.
        (_job("paused", done=False), _job("settled", done=True, result=_RESULT)),
    ],
    ids=["listed", "unlisted"],
)
async def test_a_version_built_by_a_job_is_followed_to_its_file(
    frame_store: InMemoryMaterialisationStore,
    waiting: dict[str, Any],
    ended: dict[str, Any],
) -> None:
    applied = {"Preference-Applied": "wait=20"}
    apis = _apis(
        {
            ("POST", _VERSIONS): [_accepted(_job("queued"))],
            ("GET", f"/v2/jobs/{_JOB}"): [
                httpx2.Response(200, json=waiting, headers=applied),
                httpx2.Response(200, json=ended, headers=applied),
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


async def test_a_held_read_waits_past_the_hold_it_asks_for(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """The version request and the job read ask dfo-apis to hold them, and each read's
    timeout outlasts that hold, whatever the client's own read timeout (1 s here)."""
    apis = _apis(
        {
            ("POST", _VERSIONS): [_accepted(_job("queued"))],
            ("GET", f"/v2/jobs/{_JOB}"): [
                httpx2.Response(
                    200,
                    json=_job("succeeded", result=_RESULT),
                    headers={"Preference-Applied": "wait=1"},
                )
            ],
            ("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=_facts())],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is False, result.structured_content
    held = [request for request in apis.calls if "Prefer" in request.headers]
    assert [request.method for request in held] == ["POST", "GET"]
    for request in held:
        wait = int(request.headers["Prefer"].removeprefix("wait="))
        assert wait > 1
        assert request.extensions["timeout"]["read"] > wait


async def test_a_succeeded_job_is_read_at_the_version_its_href_links(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """A job built under the dataset an identity version 1 id maps to links that
    dataset's version, whatever `dataset` member it states."""
    apis = _apis(
        {
            ("POST", f"/v2/datasets/{_OLD_ID}/versions"): [_accepted(_job("queued"))],
            ("GET", f"/v2/jobs/{_JOB}"): [
                httpx2.Response(
                    200,
                    json=_job("succeeded", result=_RESULT),
                    headers={"Preference-Applied": "wait=1"},
                )
            ],
            ("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=_facts())],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _OLD_ID})

    assert result.is_error is False, result.structured_content
    assert f"GET {_VERSIONS}/{_CV}" in apis.routes()


_OTHER_CV = "cv_" + "d" * 32


@pytest.mark.parametrize(
    ("answers", "read"),
    [
        # The latest version of the dataset asked for, whose facts name another dataset.
        ({("POST", _VERSIONS): [httpx2.Response(200, json=_facts(dataset=_ref(_OLD_ID)))]}, None),
        # A stored version asked for by its cv, whose facts name another version.
        ({("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=_facts(id=_OTHER_CV))]}, _CV),
        # A 308 to a pinned version's kept version, whose facts name the version asked for
        # instead of the one the 308 named.
        (
            {
                ("GET", f"{_VERSIONS}/{_CV}"): [
                    httpx2.Response(308, headers={"Location": f"{_VERSIONS}/{_OTHER_CV}"})
                ],
                ("GET", f"{_VERSIONS}/{_OTHER_CV}"): [httpx2.Response(200, json=_facts())],
            },
            _CV,
        ),
    ],
    ids=["latest", "stored", "redirected"],
)
async def test_facts_naming_another_pair_than_the_route_that_answered_refuse(
    frame_store: InMemoryMaterialisationStore,
    answers: dict[tuple[str, str], list[httpx2.Response]],
    read: str | None,
) -> None:
    apis = _apis({**answers, **_STORED_FILE})

    with pytest.raises(version_path.Refused) as refused:
        await version_path._read_frame(
            _client(apis),
            _DATASET,
            settings=_settings(),
            writer="test",
            deadline=CallDeadline.after(60.0),
            place_types=False,
            content_version=read,
        )

    assert refused.value.refusal.code == "upstream_error"
    assert f"GET {_ROWS}" not in apis.routes()
    assert await frame_store.list_frames() == []


class _Trickle(httpx2.AsyncByteStream):
    """A file body that sends one chunk and then stalls, as a slow stream does."""

    async def __aiter__(self) -> Any:
        yield b"PAR1"
        await asyncio.sleep(3600)


async def test_a_storage_read_that_trickles_past_the_deadline_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(lambda request: httpx2.Response(200, stream=_Trickle()), apis=None),
    )
    apis = _apis(_STORED_FILE)

    with pytest.raises(version_path.Refused) as refused:
        await asyncio.wait_for(
            version_path._fetch_file(
                _client(apis), f"{_ROWS}?format=parquet", deadline=CallDeadline.after(0.3)
            ),
            timeout=10.0,
        )

    assert refused.value.refusal.code == "service_unavailable"


async def test_a_version_past_the_row_ceiling_refuses_before_its_file_is_read() -> None:
    apis = _apis(
        {
            ("POST", _VERSIONS): [
                httpx2.Response(
                    200, json=_facts(coverage={"places": 2, "series": 2, "rows": 10**9})
                )
            ],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.structured_content is not None
    assert result.structured_content["code"] == "over_ceiling"
    assert apis.routes() == [f"POST {_VERSIONS}"]


async def test_a_job_outlasting_the_deadline_refuses_still_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)

    def spend_the_deadline() -> None:
        # Each answer leaves only the post-mint reserve of the 165 s deadline.
        clock.now = 165.0 - 30.0

    apis = _apis(
        {("POST", _VERSIONS): [_accepted(_job("running"))]},
        on_call=spend_the_deadline,
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "operation_still_processing"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["operation_id"] == _JOB
    assert apis.routes() == [f"POST {_VERSIONS}"]


async def test_a_job_read_that_asks_for_a_long_wait_is_not_read_again() -> None:
    apis = _apis(
        {
            ("POST", _VERSIONS): [_accepted(_job("running"))],
            ("GET", f"/v2/jobs/{_JOB}"): [_problem("rate_limited", retry_after=600)],
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.structured_content is not None
    assert result.structured_content["code"] == "operation_still_processing"
    assert result.structured_content["retry_after_s"] == 600
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET /v2/jobs/{_JOB}"]


@pytest.mark.parametrize(
    ("answer", "code", "retry_mode", "wait"),
    [
        (httpx2.Response(403), "upstream_error", "do_not_retry", None),
        (
            httpx2.Response(429, headers={"Retry-After": "600"}),
            "operation_still_processing",
            "retry_after_delay",
            600,
        ),
    ],
    ids=["stops", "waits"],
)
async def test_a_job_read_with_no_problem_body_is_read_by_its_status(
    answer: httpx2.Response, code: str, retry_mode: str, wait: int | None
) -> None:
    apis = _apis(
        {
            ("POST", _VERSIONS): [_accepted(_job("running"))],
            # A second read, which neither answer calls for, ends the poll.
            ("GET", f"/v2/jobs/{_JOB}"): [
                off_contract(answer, reason="a proxy's answer"),
                _problem("not_found"),
            ],
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    refused = result.structured_content
    assert refused is not None
    assert (refused["code"], refused["retry_mode"]) == (code, retry_mode)
    assert refused.get("retry_after_s") == wait
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET /v2/jobs/{_JOB}"]


async def test_an_ended_job_that_built_no_version_is_refused_unread() -> None:
    built = {"kind": "export", "href": f"{_VERSIONS}/{_CV}"}
    job = off_contract(
        _accepted(_job("succeeded", result=_RESULT) | {"result": built}),
        reason="a result of a kind this client does not read",
    )
    apis = _apis({("POST", _VERSIONS): [job]})

    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})

    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert apis.routes() == [f"POST {_VERSIONS}"]


_FAILED_JOB = {
    ("POST", _VERSIONS): [_accepted(_job("queued"))],
    ("GET", f"/v2/jobs/{_JOB}"): [
        httpx2.Response(
            200,
            json=_job("failed", problem=problem("internal_error")),
            headers={"Preference-Applied": "wait=1"},
        )
    ],
}


@pytest.mark.parametrize(
    ("answers", "code", "retry_mode", "fix"),
    [
        pytest.param(
            {("POST", _VERSIONS): [_problem("capacity_exhausted", retry_after=7)]},
            "upstream_error",
            "retry_after_delay",
            {"kind": "service_failure"},
            id="retry",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem("service_unavailable", retry_after=7)]},
            "service_unavailable",
            "retry_after_delay",
            {},
            id="service_unavailable",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem("dataset_unknown")]},
            "definition_not_held",
            "correct_and_retry",
            {"definition_id": _DATASET},
            id="dataset_unknown",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem("too_many_rows")]},
            "over_ceiling",
            "correct_and_retry",
            {},
            id="too_many_rows",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem("facet_not_available", pointer="/scope/unit")]},
            "facet_not_available",
            "correct_and_retry",
            {},
            id="facet_not_available",
        ),
        pytest.param(
            {("POST", _VERSIONS): [_problem("unit_request_unsupported")]},
            "upstream_error",
            "correct_and_retry",
            {"detail": "«because»"},
            id="fix",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [_accepted(_job("queued"))],
                ("GET", f"/v2/jobs/{_JOB}"): [_problem("not_found")],
            },
            "service_unavailable",
            "retry_after_delay",
            {"service": "dfo-apis"},
            id="job_no_longer_held",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
                ("GET", _ROWS): [_problem("version_expired")],
            },
            "upstream_error",
            "correct_and_retry",
            {"detail": "«because»"},
            id="fix_on_the_rows_route",
        ),
        pytest.param(
            _FAILED_JOB,
            "upstream_error",
            "retry_after_delay",
            {"kind": "service_failure"},
            id="failed_job",
        ),
        pytest.param(
            {
                **_FAILED_JOB,
                ("GET", f"/v2/jobs/{_JOB}"): [
                    httpx2.Response(
                        200,
                        json=_job("failed", problem=problem("member_not_resolvable")),
                        headers={"Preference-Applied": "wait=1"},
                    )
                ],
            },
            "member_not_resolvable",
            "correct_and_retry",
            {},
            id="failed_job_with_a_mapped_code",
        ),
    ],
)
async def test_a_problem_maps_by_its_code_onto_a_get_data_refusal(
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


_QUEUED = _accepted(_job("queued"))
_SUCCEEDED = httpx2.Response(
    200,
    json=_job("succeeded", result=_RESULT),
    headers={"Preference-Applied": "wait=1"},
)


@pytest.mark.parametrize(
    ("answers", "code"),
    [
        pytest.param(
            {
                ("POST", _VERSIONS): [_QUEUED],
                ("GET", f"/v2/jobs/{_JOB}"): [
                    httpx2.Response(
                        200,
                        json=_job("failed", problem=problem("dataset_unknown")),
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
                ("GET", f"{_VERSIONS}/{_CV}"): [_problem("not_found")],
            },
            "not_found",
            id="version_route",
        ),
        pytest.param(
            {
                ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
                ("GET", _ROWS): [_problem("not_found")],
            },
            "not_found",
            id="rows_route",
        ),
    ],
)
async def test_a_not_held_code_after_the_version_request_refuses_with_its_own_code(
    answers: dict[tuple[str, str], list[httpx2.Response]], code: str
) -> None:
    """Only the version request's answer says dfo-apis holds no dataset under the id. A
    failed job that states the same code, and the 404 of the version route or the rows
    route, refuse with their own code."""
    result = await _call_get_data(_apis(answers), _StubStore(None), {"spec_id": _DATASET})

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert refusal["code"] == "upstream_error", refusal
    assert refusal["upstream_code"] == code


@pytest.mark.parametrize("code", ["capacity_exhausted", "service_unavailable"])
async def test_a_retry_problem_refuses_with_the_wait_it_names(code: str) -> None:
    answers = {("POST", _VERSIONS): [_problem(code, retry_after=7)]}

    result = await _call_get_data(_apis(answers), _StubStore(None), {"spec_id": _DATASET})

    assert result.structured_content is not None
    assert result.structured_content["retry_after_s"] == 7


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


# A flow version: the canonical Parquet and the CSV file apis writes beside it, the same
# rows in the same order, then per role its `_label`, `_code`, `_party_kind`, `_type`,
# `_party_class` and `_party_whole` cells.
_FLOW = Frame.build(
    role_keys=["financingProvider", "financingRecipient"],
    rows=[
        {
            "stat_var": "dcid:Test",
            "financingProvider": provider,
            "financingRecipient": "country/KEN",
            "time_period": "2023",
            "value": value,
        }
        for provider, value in (("country/DEU", 1.5), ("dac/DACMembersTotal", 9.0))
    ],
)
_FLOW_PARQUET = frame_to_parquet_bytes(_FLOW)
# The CSV columns beside each role apis writes (`FrameRow`), `<role>_code_system` among
# them, which is no enrichment column.
_ENRICHMENT = (
    "label", "code", "code_system", "party_kind", "type", "party_class", "party_whole"
)  # fmt: skip
_FLOW_HEADER = [
    *_FLOW.columns,
    *(
        f"{role}_{field}"
        for role in ("financingProvider", "financingRecipient")
        for field in _ENRICHMENT
    ),
]
_KENYA = ["Kenya", "KEN", "ISO3166-1-alpha-3", "party", "Country", "", "false"]
# The CSV names the variable bare, `Test`, where the Parquet names it `dcid:Test`.
_FLOW_ROWS = [
    ["Test", "country/DEU", "country/KEN", "2023", "1.5", "", "", "", "",
     "Germany", "DEU", "ISO3166-1-alpha-3", "party", "Country", "official", "false", *_KENYA],
    ["Test", "dac/DACMembersTotal", "country/KEN", "2023", "9.0", "", "", "", "",
     "DAC members, Total", "", "", "total", "", "official", "true", *_KENYA],
]  # fmt: skip
_CSV_URL = "https://storage.test/working/data.csv?ttl=300"


def _flow_csv(rows: list[list[str]] = _FLOW_ROWS, *, omit: tuple[str, ...] = ()) -> bytes:
    """The CSV apis writes: Python's default dialect, minimal quoting, CRLF line ends."""
    kept = [index for index, name in enumerate(_FLOW_HEADER) if name not in omit]
    text = io.StringIO()
    csv.writer(text).writerows([[row[index] for index in kept] for row in [_FLOW_HEADER, *rows]])
    return text.getvalue().encode()


def _flow_apis(csv_bytes: bytes, *, pinned: bool = False) -> _Apis:
    facts = _facts(
        rows_sha256=frame_sha256(frame_from_verified_parquet_bytes(_FLOW_PARQUET)),
        files={
            "parquet": {
                "href": f"{_ROWS}?format=parquet",
                "bytes": len(_FLOW_PARQUET),
                "sha256": hashlib.sha256(_FLOW_PARQUET).hexdigest(),
                "state": "stored",
            },
            "csv": {
                "href": f"{_ROWS}?format=csv",
                "bytes": len(csv_bytes),
                "sha256": hashlib.sha256(csv_bytes).hexdigest(),
                "state": "stored",
            },
        },
    )
    signed = {"parquet": _SIGNED_URL, "csv": _CSV_URL}

    class _ByFormat(_Apis):
        def __call__(self, request: httpx2.Request) -> httpx2.Response:
            if request.url.path == _ROWS:
                self.calls.append(request)
                location = signed[request.url.params["format"]]
                return httpx2.Response(302, headers={"Location": location})
            return super().__call__(request)

    route = ("GET", f"{_VERSIONS}/{_CV}") if pinned else ("POST", _VERSIONS)
    return _ByFormat({route: [httpx2.Response(200, json=facts)]}, lambda: None)


def _serve_files(monkeypatch: pytest.MonkeyPatch, csv_bytes: bytes) -> None:
    files = {_SIGNED_URL: _FLOW_PARQUET, _CSV_URL: csv_bytes}
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: httpx2.Response(200, content=files[str(request.url)]), apis=None
        ),
    )


async def test_place_types_are_read_from_the_version_csv(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_bytes = _flow_csv()
    _serve_files(monkeypatch, csv_bytes)
    apis = _flow_apis(csv_bytes)

    result = await _call_get_data(
        apis, _StubStore(None), {"spec_id": _DATASET, "place_types": True}
    )

    assert result.is_error is False, result.structured_content
    assert sorted(f"{r.method} {r.url.path}?{r.url.params['format']}" for r in apis.calls[1:]) == [
        f"GET {_ROWS}?csv",
        f"GET {_ROWS}?parquet",
    ]
    columns = (
        "financingProvider_party_class",
        "financingProvider_party_kind",
        "financingProvider_party_whole",
        "financingProvider_type",
        "financingRecipient_party_class",
        "financingRecipient_party_kind",
        "financingRecipient_party_whole",
        "financingRecipient_type",
    )
    pair = frame_ref_for(
        spec_id=_DATASET,
        content_version=_CV,
        columns=columns,
        artifact_digest=hashlib.sha256(csv_bytes).hexdigest(),
    )
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == pair.model_dump(mode="json")
    assert sorted(result.structured_content["role_keys"]) == sorted(
        ["financingProvider", "financingRecipient", *columns]
    )
    held = await frame_store.get(pair)
    assert held is not None
    rows = {
        row["financingProvider"]: row
        for row in held[0].table.select(["financingProvider", *columns]).to_pylist()
    }
    assert rows["dac/DACMembersTotal"]["financingProvider_party_kind"] == "total"
    assert rows["dac/DACMembersTotal"]["financingProvider_party_whole"] == "true"
    assert rows["dac/DACMembersTotal"]["financingProvider_type"] == "untyped"
    assert rows["country/DEU"]["financingProvider_type"] == "Country"
    assert rows["country/DEU"]["financingRecipient_party_class"] == "untyped"
    assert "financingProvider_label" not in held[0].columns
    assert "financingProvider_code_system" not in held[0].columns
    assert set(held[0].table["stat_var"].to_pylist()) == {"dcid:Test"}
    # The version's canonical frame is held under its own pair, without the types.
    canonical = await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV))
    assert canonical is not None
    assert not set(columns) & set(canonical[0].columns)


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param((), id="typed"),
        pytest.param(tuple(_FLOW_HEADER[len(_FLOW.columns) :]), id="no-enrichment"),
        pytest.param(
            ("financingRecipient_type", "financingProvider_type"),
            id="no-place-types",
        ),
        pytest.param(("financingRecipient_type",), id="missing-one-type"),
        pytest.param(("financingProvider_party_kind",), id="missing-party-kind"),
    ],
)
async def test_read_version_types_checks_the_pinned_versions_type_columns(
    frame_store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    missing: tuple[str, ...],
) -> None:
    csv_bytes = _flow_csv(omit=missing)
    _serve_files(monkeypatch, csv_bytes)
    apis = _flow_apis(csv_bytes, pinned=True)
    client_holder.set_client(_client(apis))

    result = await version_path.read_typed_version(
        dataset_id=_DATASET, content_version=_CV, deadline=CallDeadline.after(60.0)
    )

    assert result.structured_content is not None
    assert apis.routes()[0] == f"GET {_VERSIONS}/{_CV}"
    if missing:
        assert result.is_error is True
        assert result.structured_content["code"] == "upstream_error"
        assert result.structured_content["retry_mode"] == "do_not_retry"
        assert "lacks" in result.structured_content["message"]
        assert "frame_ref" not in result.structured_content
    else:
        assert result.is_error is False
        held = await frame_store.get(
            FrameRef.model_validate(result.structured_content["frame_ref"])
        )
        assert held is not None
        assert held[0].table["financingRecipient_type"].to_pylist() == ["Country", "Country"]
        assert held[0].table["financingProvider_type"].to_pylist() == ["Country", "untyped"]


async def test_the_csv_and_parquet_files_are_fetched_at_once(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_bytes = _flow_csv()
    files = {_SIGNED_URL: _FLOW_PARQUET, _CSV_URL: csv_bytes}
    asked: set[str] = set()
    both_asked = asyncio.Event()

    async def storage(request: httpx2.Request) -> httpx2.Response:
        # Each file answers only once the other is asked for, so a fetch of one after
        # the other ends never sees both and fails.
        asked.add(str(request.url))
        if asked == set(files):
            both_asked.set()
        try:
            await asyncio.wait_for(both_asked.wait(), timeout=2)
        except TimeoutError:
            return httpx2.Response(503)
        return httpx2.Response(200, content=files[str(request.url)])

    monkeypatch.setattr(version_path, "storage_transport", StubTransport(storage, apis=None))

    result = await _call_get_data(
        _flow_apis(csv_bytes), _StubStore(None), {"spec_id": _DATASET, "place_types": True}
    )

    assert result.is_error is False, result.structured_content
    assert asked == set(files)


async def test_a_failing_csv_of_a_held_version_refuses_with_no_row_claim_held(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the version's canonical frame held, a CSV the file store fails surfaces as
    the CSV's refusal, with no second Parquet fetch, and the CSV is waited for once the
    store read has returned, with no rows claimed."""
    csv_bytes = _flow_csv()
    _serve_files(monkeypatch, csv_bytes)
    held = await _call_get_data(_flow_apis(csv_bytes), _StubStore(None), {"spec_id": _DATASET})
    assert held.is_error is False, held.structured_content
    set_frame_store(frame_store)
    in_flight: list[int] = []

    async def storage(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) != _CSV_URL:
            return httpx2.Response(200, content=_FLOW_PARQUET)
        await asyncio.sleep(0.2)
        in_flight.append(row_budget().in_flight)
        return httpx2.Response(503)

    monkeypatch.setattr(version_path, "storage_transport", StubTransport(storage, apis=None))
    apis = _flow_apis(csv_bytes)

    result = await _call_get_data(
        apis, _StubStore(None), {"spec_id": _DATASET, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert "CSV file answered 503" in result.structured_content["message"]
    assert [r.url.params["format"] for r in apis.calls if r.url.path == _ROWS] == ["csv"]
    assert in_flight == [0]


async def test_a_failing_parquet_file_cancels_the_csv_fetch(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Parquet file the file store fails refuses the read, and the CSV download still
    running is cancelled, not left to finish."""
    csv_bytes = _flow_csv()
    csv_asked = asyncio.Event()
    csv_ends: list[str] = []

    async def storage(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == _CSV_URL:
            csv_asked.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                csv_ends.append("cancelled")
                raise
            csv_ends.append("answered")
            return httpx2.Response(200, content=csv_bytes)
        await asyncio.wait_for(csv_asked.wait(), timeout=2)
        return httpx2.Response(503)

    monkeypatch.setattr(version_path, "storage_transport", StubTransport(storage, apis=None))

    result = await _call_get_data(
        _flow_apis(csv_bytes), _StubStore(None), {"spec_id": _DATASET, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert "Parquet file answered 503" in result.structured_content["message"]
    assert csv_ends == ["cancelled"]


async def test_a_csv_whose_rows_do_not_line_up_with_the_parquet_is_refused(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    swapped = [_FLOW_ROWS[1], _FLOW_ROWS[0]]
    csv_bytes = _flow_csv(swapped)
    _serve_files(monkeypatch, csv_bytes)

    result = await _call_get_data(
        _flow_apis(csv_bytes), _StubStore(None), {"spec_id": _DATASET, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert "do not line up" in result.structured_content["message"]


def _series(label: str, unit: str, first: float, latest: float) -> dict[str, Any]:
    """A facts `series` entry from `first` in 2015 to `latest` in 2023, its lowest the
    smaller and its highest the larger."""
    low, high = sorted([(first, "2015"), (latest, "2023")])
    return {
        "label": label,
        "unit": unit,
        "first": {"period": "2015", "value": first},
        "latest": {"period": "2023", "value": latest},
        "lowest": {"period": low[1], "value": low[0]},
        "highest": {"period": high[1], "value": high[0]},
    }


async def _version_digest(facts: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The text and `_meta` of an unscoped `get_data` reading a version of `facts`."""
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=facts)], **_STORED_FILE})
    result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET})
    assert result.is_error is False, result.structured_content
    return text_of(result), dict(result.meta or {})


async def test_a_version_digest_states_the_series_source_and_warnings_its_facts_carry(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    facts = _facts(
        series=[
            _series("Kenya", "US dollars", 1.0, 3.0),
            _series("Uganda", "US dollars", 4.0, 2.0),
        ],
        coverage={
            "places": 2,
            "from": 2015,
            "to": 2023,
            "series": 2,
            "rows": 2,
            "held_back": ["2024 (projected)"],
        },
        warnings=[
            {"code": "coverage_below_scope", "severity": "warn", "detail": "Two years are thin."},
            {"code": "loose_match", "severity": "info", "detail": "The measure matched loosely."},
            {"code": "loose_match", "severity": "info"},
        ],
        party_totals_left_out=[{"id": "dac/donors", "label": "DAC donors"}],
    )

    text, meta = await _version_digest(facts)

    lines = text.split("\n\n")
    assert lines[:4] == [
        "Aid to Kenya and Uganda in 2023.",
        "Coverage: 2 places, 2015 to 2023, 2 series, 2 rows.",
        "Two years are thin.",
        "Values in US dollars.",
    ]
    series = lines[4].splitlines()
    assert [line.split(":")[0] for line in series] == ["Kenya", "Uganda"]
    assert "(2015)" in series[0] and "(2023)" in series[0]
    assert lines[5:] == [
        "Source: OECD DAC2a.",
        "Held back from the frame: 2024 (projected).",
        "Left out of the frame: 1 group total (DAC donors).",
        "The measure matched loosely.",
    ]
    at = len("\n\n".join(lines[:4]).splitlines()) + 1
    assert meta[DIGEST_LIST_LINES_META_KEY] == [[at, at + 1], [at + 1, at + 2]]


async def test_a_version_past_the_series_cap_states_its_split(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    facts = _facts(
        series=[_series(f"Place {at}", "US dollars", 1.0, 2.0) for at in range(12)],
        series_total=12,
        dimensions=[
            {
                "name": "financingRecipient",
                "count": 6,
                "axis": "destination",
                "noun": {"singular": "recipient", "plural": "recipients"},
            },
            {"name": "years", "count": 2},
        ],
    )

    text, meta = await _version_digest(facts)

    assert "Place 0" not in text
    assert "The data is split by 6 recipients, and 12 combinations have data." in text
    assert meta[DIGEST_LIST_LINES_META_KEY] == []


_REFUSED_SHAPES = [
    ({"scope": {"entities": {"recipient": ["Kenya"]}}}, ["scope"]),
    ({"scope": {"entities": {}}}, ["scope"]),
    ({"scope": {"window": {"kind": "range", "start_year": 2020, "end_year": 2024}}}, ["scope"]),
    ({"scope": {"facets": {"unit": {"ref": "CurrencyUSD"}}}}, ["scope"]),
    ({"stat_vars": "sum"}, ["stat_vars"]),
    ({"breakdown": {"code_system": "crsPurpose", "level": 0}}, ["breakdown"]),
    (
        {"scope": {"entities": {}}, "breakdown": {"code_system": "crsPurpose", "level": 0}},
        ["scope", "breakdown"],
    ),
    ({"scope": {"entities": {}}, "stat_vars": "sum"}, ["scope", "stat_vars"]),
]


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(("arguments", "asks"), _REFUSED_SHAPES)
async def test_a_call_asking_for_a_derived_dataset_refuses_before_any_request(
    frame_store: InMemoryMaterialisationStore,
    arguments: dict[str, object],
    asks: list[str],
    background: bool,
) -> None:
    """The `/v2` routes build no derived dataset and the v1 mint door refuses a `/v2`
    id, so the call refuses by name and sends nothing: the fake fails any request."""
    apis = _apis({})
    definitions = _StubStore(None)

    with _as_the_harness():
        result = await _call_get_data(
            apis,
            definitions,
            {"spec_id": _DATASET, **arguments},
            meta=_BACKGROUND_META if background else None,
            routes_nodes=True,
        )

    assert apis.calls == []
    assert definitions.get_calls == []
    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "derived_dataset_unavailable"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    assert result.structured_content["fix"] == {"asks": asks}
    assert await frame_store.list_frames() == []


# A background call: the version request alone, answered at once.


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (httpx2.Response(200, json=_facts()), "minted"),
        (_accepted(_job("queued")), "queued"),
    ],
    ids=["stored", "building"],
)
async def test_a_background_call_sends_the_version_request_alone_and_answers_at_once(
    frame_store: InMemoryMaterialisationStore, answer: httpx2.Response, outcome: str
) -> None:
    apis = _apis({("POST", _VERSIONS): [answer]})

    with _as_the_harness():
        result = await _call_get_data(
            apis, _StubStore(None), {"spec_id": _DATASET}, meta=_BACKGROUND_META
        )

    assert result.is_error is False
    assert apis.routes() == [f"POST {_VERSIONS}"]
    assert apis.calls[0].headers["Prefer"] == "wait=0"
    assert json.loads(apis.calls[0].content) == {}
    assert background_outcome(result.structured_content) == outcome
    assert await frame_store.list_frames() == []


async def test_a_background_call_refused_by_dfo_apis_answers_the_refusal() -> None:
    apis = _apis({("POST", _VERSIONS): [_problem("dataset_unknown")]})

    with _as_the_harness():
        result = await _call_get_data(
            apis, _StubStore(None), {"spec_id": _DATASET}, meta=_BACKGROUND_META
        )

    assert background_outcome(result.structured_content) == "definition_not_held"


async def test_a_background_mark_from_an_outside_client_reads_in_the_foreground(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    with _as_the_harness(harness=False):
        result = await _call_get_data(
            apis, _StubStore(None), {"spec_id": _DATASET}, meta=_BACKGROUND_META
        )

    assert result.is_error is False, result.structured_content
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}"]
    assert result.structured_content is not None
    assert "frame_ref" in result.structured_content


_LOAD_META = {MINT_ADMISSION_META_KEY: "background_load"}


async def test_a_background_load_of_a_stored_version_reads_its_frame(
    frame_store: InMemoryMaterialisationStore, exported_spans: InMemorySpanExporter
) -> None:
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    with _as_the_harness():
        result = await _call_get_data(
            apis, _StubStore(None), {"spec_id": _DATASET}, meta=_LOAD_META
        )

    assert result.is_error is False, result.structured_content
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}"]
    assert apis.calls[0].headers["Prefer"] == "wait=0"
    assert json.loads(apis.calls[0].content) == {"priority": "background"}
    assert await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV)) is not None
    spans = exported_spans.get_finished_spans()
    assert any((s.attributes or {}).get(BACKGROUND_MINT_SPAN_ATTRIBUTE) for s in spans)


async def test_a_background_load_starts_a_build_and_waits_for_none(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """The job's 202 ends the call: it holds no request open and reads the job never."""
    apis = _apis({("POST", _VERSIONS): [_accepted(_job("queued"), retry_after=7)]})

    with _as_the_harness():
        result = await _call_get_data(
            apis, _StubStore(None), {"spec_id": _DATASET}, meta=_LOAD_META
        )

    assert background_outcome(result.structured_content) == "operation_still_processing"
    assert apis.routes() == [f"POST {_VERSIONS}"]
    assert apis.calls[0].headers["Prefer"] == "wait=0"
    assert json.loads(apis.calls[0].content) == {"priority": "background"}
    assert await frame_store.list_frames() == []


@pytest.mark.parametrize(
    ("meta", "harness"),
    [(_LOAD_META, False), ({MINT_ADMISSION_META_KEY: "foreground"}, True), (None, True)],
    ids=["load_not_the_harness", "other_value", "unmarked"],
)
async def test_any_other_call_asks_for_a_foreground_build_and_waits(
    frame_store: InMemoryMaterialisationStore, meta: dict[str, Any] | None, harness: bool
) -> None:
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    with _as_the_harness(harness=harness):
        result = await _call_get_data(apis, _StubStore(None), {"spec_id": _DATASET}, meta=meta)

    assert result.is_error is False, result.structured_content
    assert apis.calls[0].headers["Prefer"] == "wait=60"
    assert json.loads(apis.calls[0].content) == {}


@pytest.mark.parametrize(
    ("structured", "word"),
    [
        ({"spec_id": "s", BACKGROUND_OUTCOME_KEY: "queued"}, "queued"),
        ({"code": "service_unavailable", "fix": {}}, "service_unavailable"),
        ({"spec_id": "s"}, "answered"),
        (None, "answered"),
    ],
    ids=["outcome", "refusal", "frame", "nothing"],
)
def test_a_background_calls_answer_reads_as_one_word(
    structured: dict[str, Any] | None, word: str
) -> None:
    assert background_outcome(structured) == word


# A recorded root read again for a refresh or a rolling replay.


def _record(**fields: Any) -> MintRecord:
    pair = FrameRef(spec_id=_DATASET, content_version="cv_" + "0" * 32)
    return MintRecord(frame=pair, dataset=pair, options=dict(DEFAULT_MINT_OPTIONS), **fields)


async def _read_root(record: MintRecord, apis: _Apis) -> Any:
    client_holder.set_client(_client(apis))
    return await version_path.read_recorded_root(record, deadline=CallDeadline.after(60.0))


async def test_a_recorded_root_is_read_at_its_datasets_latest_version(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    read = await _read_root(_record(), apis)

    pair = FrameRef(spec_id=_DATASET, content_version=_CV)
    assert read == version_path.RootRead(frame=pair, dataset=pair)
    assert apis.routes() == [f"POST {_VERSIONS}", f"GET {_ROWS}"]
    assert await frame_store.get(pair) is not None


async def test_a_recorded_root_with_type_columns_is_read_with_the_places_types(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_bytes = _flow_csv()
    _serve_files(monkeypatch, csv_bytes)
    apis = _flow_apis(csv_bytes)
    record = _record()
    record = record.model_copy(
        update={"options": {**record.options, "columns": ["party_kind", "type"]}}
    )

    read = await _read_root(record, apis)

    assert isinstance(read, version_path.RootRead)
    assert read.dataset == FrameRef(spec_id=_DATASET, content_version=_CV)
    assert read.frame != read.dataset
    assert sorted(r.url.params["format"] for r in apis.calls[1:]) == ["csv", "parquet"]
    assert await frame_store.get(read.frame) is not None


async def test_a_recorded_root_whose_version_is_building_answers_pending_at_once() -> None:
    apis = _apis({("POST", _VERSIONS): [_accepted(_job("running"), retry_after=7)]})

    read = await _read_root(_record(), apis)

    assert read == version_path.VersionPending(job_id=_JOB, status="running", retry_after_s=7.0)
    assert apis.routes() == [f"POST {_VERSIONS}"]


@pytest.mark.parametrize(
    ("fields", "options", "asks"),
    [
        ({"scope": {"window": {"kind": "latest"}}}, {}, ["scope"]),
        ({}, {"groupby": {"by": ["time_period"], "op": "sum"}}, ["stat_vars"]),
        ({}, {"without_party_totals": True}, ["without_party_totals"]),
        ({}, {"columns": ["financingProvider_label"]}, ["columns"]),
    ],
    ids=["scope", "sum", "cut", "other-columns"],
)
async def test_a_recorded_root_asking_for_a_derived_dataset_refuses_before_any_request(
    fields: dict[str, Any], options: dict[str, Any], asks: list[str]
) -> None:
    apis = _apis({})
    record = _record(**fields)
    record = record.model_copy(update={"options": {**record.options, **options}})

    read = await _read_root(record, apis)

    assert apis.calls == []
    assert read.structured_content["code"] == "derived_dataset_unavailable"
    assert read.structured_content["fix"] == {"asks": asks}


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

    monkeypatch.setattr(version_path, "storage_transport", StubTransport(storage, apis=None))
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


async def test_a_held_frame_whose_rows_are_not_the_versions_refuses_when_verified(
    frame_store: InMemoryMaterialisationStore,
) -> None:
    """With the frame store's content-version check on, a read-back of a held version
    hashes the held rows against the `rows_sha256` its facts name."""
    settings = _settings(frame_store_verify_content_version=True)

    async def read(facts: dict[str, Any]) -> Any:
        apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=facts)], **_STORED_FILE})
        return await version_path._read_frame(
            _client(apis),
            _DATASET,
            settings=settings,
            writer="test",
            deadline=CallDeadline.after(60.0),
            place_types=False,
        )

    await read(_facts())
    with pytest.raises(version_path.Refused) as refused:
        await read(_facts(rows_sha256="f" * 64))

    assert refused.value.refusal.code == "frame_integrity_failed"


@pytest.mark.parametrize("place_types", [False, True])
async def test_a_version_read_writes_no_mint_record_and_reads_back_as_the_version(
    frame_store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch, place_types: bool
) -> None:
    """The store holds the version's frame with no mint record, so a reader of the
    pair finds the `/v2` version, which no version 1 route serves. A frame read with
    `place_types` is held under its own rendering pair, which reads back as the
    version's canonical pair."""
    if place_types:
        csv_bytes = _flow_csv()
        _serve_files(monkeypatch, csv_bytes)
        apis = _flow_apis(csv_bytes)
    else:
        apis = _apis({("POST", _VERSIONS): [httpx2.Response(200, json=_facts())], **_STORED_FILE})

    result = await _call_get_data(
        apis, _StubStore(None), {"spec_id": _DATASET, "place_types": place_types}
    )

    assert result.is_error is False, result.structured_content
    assert result.structured_content is not None
    read_pair = FrameRef.model_validate(result.structured_content["frame_ref"])
    assert (read_pair.content_version != _CV) is place_types
    assert await frame_store.get_mint_record(read_pair) is None
    # The server's lifespan closed the store it served with; read the one it wrote to.
    set_frame_store(frame_store)
    read = await frame_mint_record(
        read_pair.spec_id, read_pair.content_version, logger=logging.getLogger(__name__)
    )
    assert read == FrameNotNamed(version=FrameRef(spec_id=_DATASET, content_version=_CV))


def _rank() -> dict[str, Any]:
    return {
        "inputs": {"data": {"dataset": _OLD_ID, "version": "cv_" + "1" * 32}},
        "steps": [
            {
                "as": "top",
                "op": "rank",
                "input": "data",
                "by": "value",
                "limit": 2,
                "order": "desc",
                "period": 2023,
            }
        ],
    }


def _created() -> dict[str, Any]:
    definition = identity_v2.edited("groupby-level", **_rank())
    return dataset(_DATASET, kind="derived", definition=definition)


def _stored(created: dict[str, Any], *, new: bool = True) -> httpx2.Response:
    """Route 5's answer to a derive: 201 with the dataset's link when `new`, else 200."""
    headers = {"Location": created["links"]["versions"].removesuffix("/versions")} if new else {}
    return httpx2.Response(201 if new else 200, json=created, headers=headers)


@pytest.mark.parametrize("queued", [False, True])
async def test_derived_dataset_builds_from_the_fetched_version(
    frame_store: InMemoryMaterialisationStore, queued: bool
) -> None:
    facts = _facts(inputs={"data": _rank()["inputs"]["data"]["version"]})
    job = _job("queued")
    done = _job("succeeded", result=_RESULT)
    apis = _apis(
        {
            ("POST", "/v2/datasets"): [_stored(_created(), new=not queued)],
            ("POST", _VERSIONS): [_accepted(job) if queued else _built(facts)],
            ("GET", f"/v2/jobs/{_JOB}"): [httpx2.Response(200, json=done)],
            ("GET", f"{_VERSIONS}/{_CV}"): [httpx2.Response(200, json=facts)],
            **_STORED_FILE,
        }
    )
    client_holder.set_client(_client(apis))
    result = await version_path.read_derived_dataset(
        derive=_rank(), deadline=CallDeadline.after(60.0)
    )

    assert isinstance(result, version_path.DerivedDatasetRead)
    assert result.ref == FrameRef(spec_id=_DATASET, content_version=_CV)
    assert await frame_store.get(result.ref) is not None
    assert result.facts == facts
    assert result.role_keys == ("observationAbout",)
    assert result.stat_var_count == 1
    assert json.loads(apis.calls[0].content) == {"derive": _rank()}
    assert apis.routes() == [
        "POST /v2/datasets",
        f"POST {_VERSIONS}",
        *([f"GET /v2/jobs/{_JOB}", f"GET {_VERSIONS}/{_CV}"] if queued else []),
        f"GET {_ROWS}",
    ]

    # `download_data` links the file of the ranked version, like any fetched frame's.
    linked = await download_data(frame_ref={**result.ref.model_dump()}, format="parquet")
    assert linked.structured_content is not None, text_of(linked)
    assert linked.structured_content["exported_frame_ref"] == result.ref.model_dump()
    assert linked.structured_content["url"].endswith(f"{_ROWS}?format=parquet")


@pytest.mark.parametrize(
    "failure",
    [
        "floating",
        "withdrawn",
        "definition",
        "changed_step",
        "inputs",
        "wrong_version",
        "wrong_dataset",
    ],
)
async def test_derived_dataset_refuses_before_reading_or_saving_the_wrong_file(
    frame_store: InMemoryMaterialisationStore, failure: str
) -> None:
    derive = _rank()
    created = _created()
    facts = _facts(inputs={"data": derive["inputs"]["data"]["version"]})
    if failure == "floating":
        derive["inputs"]["data"] = _OLD_ID
    elif failure == "definition":
        created["definition"]["inputs"]["data"]["dataset"] = _DATASET
    elif failure == "changed_step":
        created["definition"]["steps"][0]["period"] = 2022
    elif failure == "inputs":
        del facts["inputs"]
    elif failure == "wrong_version":
        facts["inputs"]["data"] = _CV
    elif failure == "wrong_dataset":
        facts["dataset"] = {"id": _OLD_ID, "href": f"/v2/datasets/{_OLD_ID}"}
    apis = _apis(
        {
            ("POST", "/v2/datasets"): [
                _problem("version_withdrawn") if failure == "withdrawn" else _stored(created)
            ],
            ("POST", _VERSIONS): [httpx2.Response(200, json=facts)],
        }
    )
    client_holder.set_client(_client(apis))
    result = await version_path.read_derived_dataset(
        derive=derive, deadline=CallDeadline.after(60.0)
    )

    assert not isinstance(result, version_path.DerivedDatasetRead)
    assert result.is_error and result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    if failure == "withdrawn":
        assert result.structured_content["upstream_code"] == "version_withdrawn"
    assert await frame_store.get(FrameRef(spec_id=_DATASET, content_version=_CV)) is None
    if failure == "floating":
        assert not apis.calls
    elif failure in {"withdrawn", "definition", "changed_step"}:
        assert apis.routes() == ["POST /v2/datasets"]
