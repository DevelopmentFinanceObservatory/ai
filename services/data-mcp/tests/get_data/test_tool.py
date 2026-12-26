"""Tests for the `get_data` tool: the mint call, scope surgery, and refusals."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import functools
import hashlib
import io
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar, override

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import (
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import KIND_COLUMNS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.rendering import record_bare_read
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import (
    DIGEST_LIST_LINES_META_KEY,
    FRAME_REF_META_KEY,
    MINT_ADMISSION_META_KEY,
    MOVES_META_KEY,
)
from common.service.call_limit import CallDeadline
from common.service.caller import conversation_caller, supplied_caller
from common.service.supplied_call import supplying_call
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.identity import IdentityMismatch, canonicalize, spec_id_for
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.frames.fetch import FLOW_PARTY_ROLE_COLUMNS, kind_columns_refusal
from data_mcp.frames.parse import frame_from_parquet_bytes
from data_mcp.frames.register import CANONICAL_FRAME_RENDERING, MaterialisationOutcome
from data_mcp.frames.series_statistics import SeriesStatisticsSchemaError
from data_mcp.frames.stat_var_list import (
    COMPONENT_STAT_VARS_OMITTED_KEY,
    MAX_LISTED_STAT_VARS,
    STAT_VARS_OMITTED_KEY,
    with_stat_var_list,
)
from data_mcp.get_data import mint as get_data_mint
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data.admission import (
    BACKGROUND_MINT_SPAN_ATTRIBUTE,
    BACKGROUND_OUTCOME_KEY,
    MINT_ADMISSION_HEADER,
    Admission,
    background_outcome,
)
from data_mcp.get_data.digest import DEGRADED_FRAME_NOTE, NOTE_CHAR_BUDGET
from data_mcp.get_data.ledger import HeldMint
from data_mcp.get_data.manifest import Manifest, SeriesStatisticsModel, strip_manifest
from data_mcp.get_data.mint import RootMint
from data_mcp.get_data.statistics_digest import STATISTICS_UNFETCHED
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.server import _lifespan as data_mcp_lifespan
from data_mcp.server import mcp
from data_mcp.settings import Settings, settings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import (
    DEADLINE_RETRY_AFTER_S,
    DIRECT_CALL_BUDGET,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
    use_call_budget,
)
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.operations import QueuedOperation, ResolvedOperation
from dfo_analysis_engine.vocabulary.place_type import PARTY_KINDS
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from fastmcp.exceptions import ResourceError
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.clock import FakeClock
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.artifacts import content_version_of, digest_of
from ..support.get_data_tool import (
    _BACKGROUND_META,
    _SECTOR_BREAKDOWN,
    _SECTOR_BREAKDOWN_GROUPBY,
    _SUM_GROUPBY,
    NODES_PATH,
    Handler,
    _as_the_harness,
    _call_get_data,
    _identity_doc,
    _manifest_response,
    _stored_definition,
    _StubStore,
    _summed_manifest_response,
    answering_nodes,
    mint_pair,
    not_held_nodes,
    stub_materialise_and_register,  # noqa: F401 -- imported for its autouse fixture
)
from ..support.node_fixtures import load_node_fixture
from ..support.resolve_results import members_result, resolve_result, resolved_result
from ..support.upstream_client import _client, _problem_body, _settings, id_token_auth, text_of


def _frame_ref(result: Any) -> dict[str, str]:
    """The `{spec_id, content_version}` a get_data result names in `_meta`."""
    return dict((result.meta or {})[FRAME_REF_META_KEY])


@pytest.fixture(autouse=True)
def _stub_description_read() -> Iterator[None]:
    """Every test here renders without a version description, so its handler need not
    answer the description route. `test_version_description.py` drives the read.

    Patched on a context of its own, so a test's `monkeypatch.undo()`, which removes
    the materialisation stub, keeps this one.
    """

    async def _no_description(**_: Any) -> None:
        return None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(get_data_mint, "fetch_version_description", _no_description)
        yield


# Store doubles


class _FailingGetStore:
    """A store whose backend is unreachable: every `.get()` refuses."""

    async def put_many(self, definitions: Any) -> None:
        raise AssertionError("no re-mint is expected in this test")

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def aclose(self) -> None:
        pass


class _MismatchStore:
    """A store whose held bytes no longer reproduce the id they're keyed under."""

    async def put_many(self, definitions: Any) -> None:
        raise AssertionError("no re-mint is expected in this test")

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        raise IdentityMismatch(expected_spec_id=spec_id, actual_spec_id="spec_" + "0" * 32)

    async def aclose(self) -> None:
        pass


class _RecordingStore:
    """A store seeded with definitions and answering `.get()` from them, that also records
    and applies every `.put_many()` write -- so a definition written by one `get_data` call is
    visible to a later `.get()` against the same instance, the way the real store is.
    """

    def __init__(self, *seeded: StoredDefinition) -> None:
        self._by_id: dict[tuple[str, int], StoredDefinition] = {
            (d.spec_id, d.schema_version): d for d in seeded
        }
        self.put_calls: list[StoredDefinition] = []

    async def put_many(self, definitions: Any) -> None:
        for definition in definitions:
            self.put_calls.append(definition)
            self._by_id[(definition.spec_id, definition.schema_version)] = definition

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        return self._by_id.get((spec_id, schema_version))

    async def aclose(self) -> None:
        pass


class _PutFailsStore:
    """A store whose `.get()` answers normally but whose backend refuses every write."""

    def __init__(self, stored: StoredDefinition) -> None:
        self._stored = stored

    async def put_many(self, definitions: Any) -> None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        return self._stored

    async def aclose(self) -> None:
        pass


class _SlowPutStore:
    """A store whose `.get()` answers normally but whose write outruns any real budget
    it's given, so a call bounded by the deadline times out under it -- distinct from
    `_PutFailsStore`'s backend-refuses-outright case."""

    def __init__(self, stored: StoredDefinition) -> None:
        self._stored = stored

    async def put_many(self, definitions: Any) -> None:
        await asyncio.sleep(1.0)

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        return self._stored

    async def aclose(self) -> None:
        pass


# Fixtures: a real identity document that reproduces its own spec_id


def _apis_rendering(options: dict[str, Any], dimensions: list[dict[str, Any]]) -> dict[str, Any]:
    """The `rendering` apis records for the mint `options` of a frame whose coverage counts
    `dimensions`: an `enrichment: "default"` request as the columns apis resolves it to
    (dfo-apis `datasets_api.default_enrichment`), the requested ones, the type column of
    each typed role and the party cells when a party role is present, sorted."""
    if options.get("enrichment") != "default":
        return options
    roles = {dimension["label"] for dimension in dimensions} - {"years"}
    typed = roles & {"observationAbout", "financingProvider", "financingRecipient"}
    kinds = KIND_COLUMNS if roles & {"financingProvider", "financingRecipient"} else ()
    columns = sorted({*(options.get("columns") or ()), *(f"{r}_type" for r in typed), *kinds})
    rendering = {
        key: value for key, value in options.items() if key not in ("enrichment", "columns")
    }
    return rendering | ({"columns": columns} if columns else {})


def _manifest_response_with_two_artifacts(
    *, spec_id: str, content_version: str = "cv_1"
) -> dict[str, Any]:
    """`_manifest_response`, but with a second, distinct artifact: a csv rendering
    another caller stored under the same pair, listed after the requested one."""
    response = _manifest_response(spec_id=spec_id, content_version=content_version)
    second = dict(response["artifacts"][0])
    second["artifact_digest"] = "sha256:" + "2" * 64
    second["rendering"] = {"bundle": False, "format": "csv"}
    second["url"] = "/links/should-not-leak-either"
    response["artifacts"].append(second)
    return response


def _manifest_response_with_statistics(
    *, spec_id: str, content_version: str = "cv_1", series_count: int = 1
) -> dict[str, Any]:
    """`_manifest_response`, plus `series_count` and a matching statistics artifact entry."""
    response = _manifest_response(spec_id=spec_id, content_version=content_version)
    response["series_count"] = series_count
    response["artifacts"].append(
        {
            "artifact_digest": "sha256:" + "5" * 64,
            "rendering": {"statistics": "series"},
            "bytes": 200,
            "media_type": "application/vnd.apache.parquet",
            "created_at": "2026-08-11T00:00:00+00:00",
            "tier": "working",
            "url": "/links/should-not-leak-stats",
        }
    )
    return response


def _mint_only_handler(
    status: int, payload: dict[str, Any] | None = None, *, content: bytes | None = None
) -> Handler:
    """Answer the mint POST with `status` and the JSON `payload`, or the raw `content`."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            if content is not None:
                return httpx2.Response(status, content=content)
            return httpx2.Response(status, json=payload)
        raise AssertionError(f"unexpected call to {request.url.path}")

    return handler


# Successful mint


async def test_successful_mint_returns_a_frame_reference_and_stripped_manifest() -> None:
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert _frame_ref(result) == {"spec_id": stored.spec_id, "content_version": "cv_1"}
    assert stored.spec_id not in text_of(result)


async def test_mint_request_body_matches_exactly() -> None:
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    identity = json.loads(stored.canonical_bytes)
    assert requests == [
        {
            "schema_version": 1,
            "input": {
                "kind": "spec_id",
                "spec_id": stored.spec_id,
                "definition": {
                    "schema_version": 1,
                    "spec_id": stored.spec_id,
                    "identity": identity,
                },
                "scope": {},
            },
            "options": {"format": "parquet", "bundle": False, "layout": "frame"},
        }
    ]


async def test_mint_request_body_matches_exactly_with_a_scope_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`test_mint_request_body_matches_exactly` only proves the whole-body shape on the
    no-scope path, where `options` is a hardcoded constant the test setup never touches.
    This proves the same on a scope-bearing request, where nothing about the body is fixed
    by test setup alone -- in particular that `options` still requests Parquet.
    """
    stored = _stored_definition(entities={"recipient": ["country/KEN"]})
    requests: list[dict[str, Any]] = []
    registered: list[dict[str, Any]] = []

    async def materialise(
        *, manifest: Manifest, options: Any, scope: Any, **_: Any
    ) -> MaterialisationOutcome:
        registered.append({"options": dict(options), "scope": dict(scope)})
        return MaterialisationOutcome(
            status="registered", attempts=0, frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Uganda", "country/UGA")]},
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["country/UGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    # The frame's mint record is written from the options and scope the mint carried.
    assert registered == [
        {
            "options": {"format": "parquet", "bundle": False, "layout": "frame"},
            "scope": {"entities": {"recipient": ["country/UGA"]}},
        }
    ]
    identity = json.loads(stored.canonical_bytes)
    assert requests == [
        {
            "schema_version": 1,
            "input": {
                "kind": "spec_id",
                "spec_id": stored.spec_id,
                "definition": {
                    "schema_version": 1,
                    "spec_id": stored.spec_id,
                    "identity": identity,
                },
                "scope": {"entities": {"recipient": ["country/UGA"]}},
            },
            "options": {"format": "parquet", "bundle": False, "layout": "frame"},
        }
    ]


async def test_mint_call_uses_retry_false_and_a_125s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(get_data_tool, "_deadline_clock", FakeClock())
    stored = _stored_definition()
    timeouts: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            timeouts.append(request.extensions["timeout"]["read"])
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    # The deadline's clock stands still, so the read timeout is the POST's 125 s bound
    # less only the microseconds the client's own retry budget, on the real clock,
    # spends between its start and the attempt.
    assert timeouts == [pytest.approx(125.0, abs=0.01)]


@pytest.mark.parametrize(
    "arguments_extra",
    [
        {},
        {"scope": {"entities": {"recipient": ["Uganda"]}}},
        {"scope": {"window": {"kind": "range", "start_year": 2020, "end_year": 2024}}},
    ],
    ids=["no_scope", "entities_override", "window_override"],
)
async def test_the_definition_sidecar_is_always_sent(arguments_extra: dict[str, Any]) -> None:
    """On a store hit, the mint request always carries the `definition` sidecar.

    `mint_spec_id` only raises `spec_not_found` when its own registry misses AND the request
    carried no `definition` sidecar. A store hit always attaches the sidecar here, whatever
    the call's scope override looks like, so `spec_not_found` can never come back from
    `/api/datasets` on this path. A store miss is different: see
    `test_registry_fallback_serves_a_definition_store_never_held` and
    `test_registry_fallback_miss_still_refuses_definition_not_held` for the sidecar-free
    fallback path this tool takes then.
    """
    stored = _stored_definition(entities={"recipient": ["country/KEN"]})
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            texts = json.loads(request.content)["texts"]
            return httpx2.Response(
                200,
                json={"results": [resolved_result(text, "country/UGA") for text in texts]},
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, **arguments_extra}
    )

    assert result.is_error is False
    assert len(requests) == 1
    definition = requests[0]["input"]["definition"]
    assert definition == {
        "schema_version": 1,
        "spec_id": stored.spec_id,
        "identity": json.loads(stored.canonical_bytes),
    }


# A mint that crosses apis' own sync budget: 202, then polled to completion

# Shaped like apis' own `op_` + sha256-hex ids (`OperationEnvelope.operation_id`'s
# own pattern constraint) so these tests exercise the real validated shape rather than
# a placeholder a stricter pattern would itself reject.
_OPERATION_ID = "op_" + hashlib.sha256(b"test-operation").hexdigest()
_OPERATION_POLL_PATH = f"/api/datasets/operations/{_OPERATION_ID}"


def _queued_handler(poll: httpx2.Response, requests: list[httpx2.Request] | None = None) -> Handler:
    """Answer the mint POST with a pending operation and its poll with `poll`, recording
    each request in `requests` when given."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        if request.url.path == "/api/datasets":
            operation = {
                "operation_id": _OPERATION_ID,
                "status": "pending",
                "poll": _OPERATION_POLL_PATH,
                "retry_after_ms": 1,
            }
            return httpx2.Response(202, json={"operation": operation})
        if request.url.path == _OPERATION_POLL_PATH:
            return httpx2.Response(poll.status_code, headers=poll.headers, content=poll.content)
        raise AssertionError(f"unexpected call to {request.url.path}")

    return handler


def _operation_done(manifest: dict[str, Any]) -> httpx2.Response:
    """The poll answer of an operation that finished with `manifest`."""
    return httpx2.Response(
        200,
        json={
            "operation": {"operation_id": _OPERATION_ID, "status": "done"},
            "manifest": manifest,
        },
    )


async def test_202_operation_polled_to_done_returns_the_same_result_as_a_sync_mint() -> None:
    stored = _stored_definition()
    calls: list[httpx2.Request] = []
    handler = _queued_handler(_operation_done(_manifest_response(spec_id=stored.spec_id)), calls)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert _frame_ref(result) == {"spec_id": stored.spec_id, "content_version": "cv_1"}
    assert [request.url.path for request in calls] == ["/api/datasets", _OPERATION_POLL_PATH]
    assert _OPERATION_ID not in text_of(result)


_HARNESS_CALLER = conversation_caller("principal/conversation")

_LOAD_META = {MINT_ADMISSION_META_KEY: "background_load"}


def _marked_background(spans: InMemorySpanExporter) -> list[ReadableSpan]:
    """The finished spans marked as a background mint's."""
    return [
        span
        for span in spans.get_finished_spans()
        if (span.attributes or {}).get(BACKGROUND_MINT_SPAN_ATTRIBUTE) is True
    ]


@pytest.mark.parametrize(
    ("meta", "harness", "admissions", "background"),
    [
        (_BACKGROUND_META, True, ["background"], "queued"),
        ({MINT_ADMISSION_META_KEY: "foreground"}, True, [None, None], None),
        (None, True, [None, None], None),
        (_BACKGROUND_META, False, [None, None], None),
        (_LOAD_META, False, [None, None], None),
    ],
    ids=["background", "other_value", "unmarked", "not_the_harness", "load_not_the_harness"],
)
async def test_a_background_call_marks_its_mint_post_and_ends_once_it_is_answered(
    meta: dict[str, Any] | None,
    harness: bool,
    admissions: list[str | None],
    background: str | None,
    exported_spans: InMemorySpanExporter,
) -> None:
    """A harness call whose `_meta` asks for a background mint sends apis the admission
    header on its mint POST and ends on apis' 202 without polling, its span marked. Any
    other call, an outside client's asking the same included, sends the header
    nowhere and polls the operation to its frame."""
    stored = _stored_definition()
    seen: list[httpx2.Request] = []
    handler = _queued_handler(_operation_done(_manifest_response(spec_id=stored.spec_id)), seen)

    with _as_the_harness(harness=harness):
        result = await _call_get_data(
            handler, _StubStore(stored), {"spec_id": stored.spec_id}, meta=meta
        )

    assert result.is_error is False
    assert [request.headers.get(MINT_ADMISSION_HEADER) for request in seen] == admissions
    assert (result.structured_content or {}).get(BACKGROUND_OUTCOME_KEY) == background
    assert len(_marked_background(exported_spans)) == (1 if background else 0)


async def test_a_background_load_mints_under_background_admission_and_answers_as_a_foreground_call(
    exported_spans: InMemorySpanExporter,
) -> None:
    """A harness call marked `background_load` sends apis the admission header on every
    request, its mint POST, operation poll and artifact link included, polls the
    operation with the progress reports a foreground call gives, and answers with the
    same digest and structured content, its span marked background."""
    stored = _stored_definition()
    seen: list[httpx2.Request] = []
    handler = _queued_handler(_operation_done(_manifest_response(spec_id=stored.spec_id)), seen)

    async def call(meta: dict[str, Any] | None) -> tuple[ToolResult, list[str | None], list[Any]]:
        """One in-process call's result, its progress messages and each request's
        admission header."""
        seen.clear()
        messages: list[str | None] = []

        async def hear(progress: float, total: float | None, message: str | None) -> None:
            messages.append(message)

        with supplying_call(meta=meta, on_progress=hear):
            result = await mcp.call_tool("get_data", {"spec_id": stored.spec_id})
        return result, messages, [request.headers.get(MINT_ADMISSION_HEADER) for request in seen]

    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp):
            set_store(_StubStore(stored))
            foreground, foreground_messages, _ = await call(None)
            assert not _marked_background(exported_spans)
            loaded, load_messages, admissions = await call(_LOAD_META)

        linked: list[str | None] = []

        def link(request: httpx2.Request) -> httpx2.Response:
            linked.append(request.headers.get(MINT_ADMISSION_HEADER))
            return httpx2.Response(200)

        for meta in (None, _LOAD_META):
            with supplying_call(meta=meta, on_progress=None):
                async with upstream.stream_link(
                    "/links/frame", timeout_s=1.0, transport=httpx2.MockTransport(link)
                ):
                    pass

    assert admissions == ["background", "background"]
    assert linked == [None, "background"]
    assert loaded.content == foreground.content
    assert loaded.structured_content == foreground.structured_content
    assert _frame_ref(loaded) == {"spec_id": stored.spec_id, "content_version": "cv_1"}
    assert load_messages
    assert load_messages == foreground_messages
    assert len(_marked_background(exported_spans)) == 1


async def test_a_background_load_apis_declines_refuses_with_the_decline_named() -> None:
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id, declined=True)
    apis.answer.set()

    with _as_the_harness():
        result = await _call_get_data(
            apis.handle_async_request,
            _StubStore(stored),
            {"spec_id": stored.spec_id},
            meta=_LOAD_META,
        )

    assert result.is_error is True
    assert background_outcome(result.structured_content) == "declined"
    assert apis.posts == 1


class _ApisStillMinting(httpx2.AsyncBaseTransport):
    """apis receiving the mint POST, as httpcore reports a written request body to
    the request's trace extension, then answering only once `answer` is set: 200,
    or `declined` apis' 503 decline of a background mint."""

    def __init__(self, spec_id: str, *, declined: bool = False) -> None:
        self.spec_id = spec_id
        self.declined = declined
        self.answer = asyncio.Event()
        self.posts = 0
        self.answered = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == NODES_PATH:
            return not_held_nodes(request)
        assert request.url.path == "/api/datasets", request.url.path
        self.posts += 1
        await _body_written(request)
        await self.answer.wait()
        self.answered = True
        if self.declined:
            return httpx2.Response(
                503,
                content=_problem_body(
                    code="service_unavailable",
                    retryable=True,
                    constraint_id="mint_background_declined",
                ),
                headers={"Retry-After": "1"},
            )
        return httpx2.Response(200, json=_manifest_response(spec_id=self.spec_id))


def _background_mints() -> list[asyncio.Task[Any]]:
    """The background mints running now (`get_data_mint.posted_in_background`)."""
    return [task for task in asyncio.all_tasks() if task.get_name().startswith("background mint")]


async def _background_call(apis: _ApisStillMinting, store: Any, *, answer: bool) -> CallToolResult:
    """One background `get_data` call from the harness against `apis`, answered by
    apis before the server shuts down when `answer`, and left unanswered at shutdown
    otherwise."""
    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        client_holder.set_client(upstream)
        with supplied_caller(_HARNESS_CALLER), _as_the_harness():
            async with Client(mcp) as client:
                set_store(store)
                result = await asyncio.wait_for(
                    client.call_tool(
                        "get_data",
                        {"spec_id": apis.spec_id},
                        raise_on_error=False,
                        meta=_BACKGROUND_META,
                    ),
                    timeout=5,
                )
                assert not apis.answered
                (posting,) = _background_mints()
                assert not posting.done()
                if answer:
                    apis.answer.set()
                    await asyncio.wait_for(posting, timeout=5)
        if not answer:
            assert posting.cancelled()
    return result


async def test_a_background_call_answers_posted_once_its_post_is_out_and_keeps_it_open() -> None:
    """The call answers "posted" while apis is still minting; the POST stays open
    until apis answers it, sent once."""
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    result = await _background_call(apis, _StubStore(stored), answer=True)

    assert result.is_error is False
    assert (result.structured_content or {})[BACKGROUND_OUTCOME_KEY] == "posted"
    assert apis.answered
    assert apis.posts == 1
    assert not _background_mints()


async def test_apis_declining_a_posted_background_mint_is_logged_as_declined(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id, declined=True)

    with caplog.at_level(logging.INFO, logger="data_mcp.get_data.mint"):
        result = await _background_call(apis, _StubStore(stored), answer=True)

    assert (result.structured_content or {})[BACKGROUND_OUTCOME_KEY] == "posted"
    (line,) = [
        r.getMessage() for r in caplog.records if "background mint answered" in r.getMessage()
    ]
    assert f"spec_id={stored.spec_id}" in line
    assert "caller=" in line
    assert "outcome=declined" in line
    assert "elapsed_s=" in line


async def test_a_background_mint_holds_no_progress_reporter_past_its_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background mint's task outlives the request, so it is given no `on_poll`,
    which would hold the request's `Context`."""
    given: list[object] = []
    attempt_mint = get_data_mint.attempt_mint

    async def recording(**kwargs: Any) -> ToolResult:
        given.append(kwargs["on_poll"])
        return await attempt_mint(**kwargs)

    monkeypatch.setattr(get_data_tool, "attempt_mint", recording)
    stored = _stored_definition()

    await _background_call(_ApisStillMinting(stored.spec_id), _StubStore(stored), answer=True)

    assert given == [None]


@pytest.mark.parametrize(
    ("structured", "word"),
    [
        ({"spec_id": "s", BACKGROUND_OUTCOME_KEY: "posted"}, "posted"),
        (
            {"code": "service_unavailable", "fix": {"constraint_id": "mint_background_declined"}},
            "declined",
        ),
        ({"code": "service_unavailable", "fix": {}}, "service_unavailable"),
        ({"spec_id": "s"}, "answered"),
        (None, "answered"),
    ],
    ids=["outcome", "declined", "refusal", "frame", "nothing"],
)
def test_a_background_calls_answer_reads_as_one_word(
    structured: dict[str, Any] | None, word: str
) -> None:
    assert background_outcome(structured) == word


async def test_a_foreground_mint_of_an_open_background_post_takes_its_answer() -> None:
    """apis would run the same mint twice, so the run's own call for the frame a
    background POST is still minting posts nothing and answers from that POST."""
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        client_holder.set_client(upstream)
        with supplied_caller(_HARNESS_CALLER), _as_the_harness():
            async with Client(mcp) as client:
                set_store(_StubStore(stored))
                arguments = {"spec_id": stored.spec_id}
                await client.call_tool(
                    "get_data", arguments, raise_on_error=False, meta=_BACKGROUND_META
                )
                foreground = asyncio.ensure_future(
                    client.call_tool("get_data", arguments, raise_on_error=False)
                )
                for _ in range(20):
                    await asyncio.sleep(0.01)
                assert apis.posts == 1
                assert not foreground.done()

                apis.answer.set()
                result = await asyncio.wait_for(foreground, timeout=5)

    assert result.is_error is False
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


async def test_a_background_call_for_a_request_already_being_posted_answers_joined_unsent() -> None:
    """A background call for the frame a foreground POST is still minting sends
    nothing, since apis would run the same mint twice, and answers `joined` at once."""
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        client_holder.set_client(upstream)
        with _as_the_harness():
            async with Client(mcp) as client:
                set_store(_StubStore(stored))
                arguments = {"spec_id": stored.spec_id}
                foreground = asyncio.ensure_future(
                    client.call_tool("get_data", arguments, raise_on_error=False)
                )
                for _ in range(20):
                    await asyncio.sleep(0.01)
                assert apis.posts == 1

                joined = await asyncio.wait_for(
                    client.call_tool(
                        "get_data", arguments, raise_on_error=False, meta=_BACKGROUND_META
                    ),
                    timeout=5,
                )
                assert apis.posts == 1
                apis.answer.set()
                await asyncio.wait_for(foreground, timeout=5)

    assert (joined.structured_content or {})[BACKGROUND_OUTCOME_KEY] == "joined"
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _ApisFirstPostOpen(httpx2.AsyncBaseTransport):
    """apis holding the first mint POST open until `answer` is set, then answering it
    `first`, and answering every later POST 200 after a short hold, long enough for
    every call waiting on it to wake before it ends. Each POST is reported written out
    to the request's trace extension on arrival, as httpcore reports it, except that a
    `first` exception fails the first POST's connection before its body is written."""

    def __init__(self, first: httpx2.Response | Exception) -> None:
        self.first = first
        self.answer = asyncio.Event()
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        first = self.posts == 1
        if not (first and isinstance(self.first, Exception)):
            await _body_written(request)
        if not first:
            await asyncio.sleep(0.05)
            return httpx2.Response(200, json={})
        await self.answer.wait()
        if isinstance(self.first, Exception):
            raise self.first
        return self.first


_REQUEST_BODY = {"input": {"spec_id": "spec"}}

# A deadline under which `DIRECT_CALL_BUDGET`, the default, sends a mint POST.
_DIRECT_DEADLINE_S = 120.0

# A budget whose deadline runs out long before apis answers the open POST.
_SHORT_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=0.2,
    mint_timeout_s=0.1,
    min_mint_timeout_s=0.1,
    post_mint_reserve_s=0.05,
)


async def _open_post(
    upstream: UpstreamClient, apis: _ApisFirstPostOpen, *, admission: Any = None
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `_REQUEST_BODY` under the default budget, once apis has its POST."""
    task = asyncio.create_task(
        get_data_mint._post_mint(
            upstream,
            _REQUEST_BODY,
            spec_id="spec",
            settings=_settings(),
            deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
            admission=admission,
        )
    )
    while apis.posts == 0 and not task.done():
        await asyncio.sleep(0.01)
    assert apis.posts == 1, await task
    return task


async def test_a_foreground_mint_out_of_time_on_an_open_post_refuses_without_posting() -> None:
    """A foreground call joined to an open POST of the same request waits up to its own
    deadline. When that runs out first it refuses `mint_rejoinable`, retryable, and
    sends nothing, so apis never runs the mint twice. The open POST answers its caller."""
    apis = _ApisFirstPostOpen(httpx2.Response(200, json={}))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            with use_call_budget(_SHORT_BUDGET):
                joined = await get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(0.3),
                )
            assert apis.posts == 1
            apis.answer.set()
            answered = await open_post

    assert isinstance(joined, ToolResult)
    refusal = joined.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert refusal["fix"]["spec_id"] == "spec"
    assert refusal["fix"]["waited_s"] >= 0.0
    assert "elapsed_s" not in refusal["fix"]
    assert isinstance(answered, httpx2.Response)
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _AnsweringApis(httpx2.AsyncBaseTransport):
    """apis answering 200 to the one POST it gets."""

    def __init__(self) -> None:
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await _body_written(request)
        return httpx2.Response(200, json={})


async def test_a_mint_admitted_at_the_last_instant_of_its_wait_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slot wait is sized to leave the POST its minimum. The slot frees at the
    wait's last instant and the scheduler overshoots it by 0.3 s, which the sizing's
    margin absorbs, so `_send_mint` sends the POST instead of refusing it as short."""
    clock = FakeClock()
    budget = EXTERNAL_CALL_BUDGET
    deadline = CallDeadline(expires_at=budget.deadline_s or 0.0, clock=clock)
    held = HeldMint(request_key="k", started_at=0.0, answer_by=100.0, expires_at=130.0)
    # Leave the call with only a little more than the minimum when the wait starts.
    clock.now = deadline.expires_at - budget.post_mint_reserve_s - budget.min_mint_timeout_s - 2.0

    async def admit_at_the_last_instant(**kwargs: Any) -> HeldMint:
        clock.now += kwargs["wait_s"] + 0.3
        return held

    monkeypatch.setattr(get_data_mint._mint_ledger, "admit_within", admit_at_the_last_instant)
    apis = _AnsweringApis()

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        with use_call_budget(budget):
            admitted = await get_data_mint._admit_external_mint(
                request_key="k",
                spec_id="spec",
                settings=_settings(),
                deadline=deadline,
                slot_wait_ends=clock.now + get_data_mint._MINT_SLOT_WAIT_S,
            )
            assert admitted is held
            sent = await get_data_mint._send_mint(
                upstream,
                _REQUEST_BODY,
                held=held,
                spec_id="spec",
                deadline=deadline,
                admission=None,
                written=get_data_mint._WrittenOut(on_sent=None, held=held, clock=clock),
            )

    assert isinstance(sent, httpx2.Response)
    assert apis.posts == 1


async def test_a_foreground_mint_joined_to_an_open_post_raises_its_failure() -> None:
    """A failure of the open POST reaches the call that joined it, which posts nothing."""
    apis = _ApisFirstPostOpen(
        httpx2.Response(404, content=_problem_body(code="spec_not_found", retryable=False))
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            apis.answer.set()
            with pytest.raises(UpstreamError) as from_open:
                await open_post
            with pytest.raises(UpstreamError) as from_joined:
                await joined

    assert from_joined.value.code == from_open.value.code == "spec_not_found"
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


async def test_a_foreground_mint_joined_to_a_post_whose_caller_went_away_takes_its_answer() -> None:
    """The POST outlives the call that sent it while another call waits on it, so the
    joined call takes apis' answer and nothing is posted twice."""
    apis = _ApisFirstPostOpen(httpx2.Response(200, json={}))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis)
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            open_post.cancel()
            await asyncio.sleep(0.05)
            apis.answer.set()
            answered = await joined

    assert open_post.cancelled()
    assert isinstance(answered, httpx2.Response)
    assert answered.status_code == 200
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _ApisAnswersAfter(httpx2.AsyncBaseTransport):
    """apis answering 200 to each mint POST `answer_s` after its body is written out,
    `write_after_s` after the POST opens, recording each POST closed before it
    answered."""

    def __init__(self, answer_s: float, *, write_after_s: float = 0.0) -> None:
        self.answer_s = answer_s
        self.write_after_s = write_after_s
        self.posts = 0
        self.closed = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await asyncio.sleep(self.write_after_s)
        await _body_written(request)
        try:
            await asyncio.sleep(self.answer_s)
        except asyncio.CancelledError:
            self.closed += 1
            raise
        return httpx2.Response(200, json={})


# A budget whose POST may run 5 s, far past the 0.4 s a starter has left.
_LONG_POST_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=0.3,
    mint_timeout_s=5.0,
    min_mint_timeout_s=0.1,
    post_mint_reserve_s=0.1,
)


def _post_mint_within(
    upstream: UpstreamClient, seconds: float, *, body: Mapping[str, Any] = _REQUEST_BODY
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `body` under `_LONG_POST_BUDGET` with `seconds` left."""
    with use_call_budget(_LONG_POST_BUDGET):
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                body,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(seconds),
            )
        )


@pytest.mark.parametrize("write", ["before_the_senders_deadline", "after_it"])
async def test_a_joined_mint_with_time_left_takes_the_answer_after_the_senders_deadline(
    write: str,
) -> None:
    """The call that sent the POST refuses at its own deadline, while the call that
    joined it, with time left, takes apis' answer that arrives after. The POST is still
    open when the sender leaves, whether or not its body was written yet, so the sender
    is told a short wait, and a repeat it sends at once joins the POST."""
    apis = _ApisAnswersAfter(
        0.6, write_after_s=0.0 if write == "before_the_senders_deadline" else 0.6
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.4)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 5.0)
            refused = await sender
            repeat = _post_mint_within(upstream, 5.0)
            answered, repeated = await asyncio.gather(joined, repeat)

    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_after_s"] == DEADLINE_RETRY_AFTER_S
    assert "waited_s" in refusal["fix"]
    assert "elapsed_s" not in refusal["fix"]
    for response in (answered, repeated):
        assert isinstance(response, httpx2.Response), response
        assert response.status_code == 200
    assert apis.posts == 1
    assert apis.closed == 0
    assert not get_data_mint._open_mint_posts


async def test_a_joiner_that_closes_a_written_post_refuses_for_its_ledger_window() -> None:
    """The last call waiting on a written POST closes it when it stops waiting, and the
    ledger then holds the request for its window. That call is told the window, as a
    sender that closes its own POST is, and a repeat sent at once is refused for it."""
    apis = _ApisAnswersAfter(3.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.4)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 0.8)
            await sender
            closed = await joined
            repeat = await _post_mint_within(upstream, 5.0)

    assert isinstance(closed, ToolResult) and isinstance(repeat, ToolResult)
    refusal = closed.structured_content or {}
    repeated = repeat.structured_content or {}
    assert refusal["code"] == repeated["code"] == "service_unavailable"
    assert "elapsed_s" in refusal["fix"]
    assert abs(refusal["retry_after_s"] - repeated["retry_after_s"]) < 1.0
    assert apis.closed == 1


class _ApisAnswersOnRelease(httpx2.AsyncBaseTransport):
    """apis answering 200 to the mint POST once `release` is set, after its body is
    written out."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.posts = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.posts += 1
        await _body_written(request)
        await self.release.wait()
        return httpx2.Response(200, json={})


async def test_a_joiner_takes_the_answer_of_a_post_that_ended_before_its_done_callback_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A joiner that stops waiting once the POST's task has ended, before the task's
    done callback (`_post_ended`) has run, takes apis' answer, as the sender does. The
    test holds the callback until both calls have returned, so the joiner always meets
    that order."""
    held_callbacks: list[Callable[[], None]] = []
    post_ended = get_data_mint._post_ended

    def hold(task: asyncio.Task[Any], **kwargs: Any) -> None:
        held_callbacks.append(functools.partial(post_ended, task, **kwargs))

    monkeypatch.setattr(get_data_mint, "_post_ended", hold)
    apis = _ApisAnswersOnRelease()

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            sender = _post_mint_within(upstream, 0.6)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joined = _post_mint_within(upstream, 0.6)
            while not any(post.waiting == 2 for post in get_data_mint._open_mint_posts.values()):
                await asyncio.sleep(0.01)
            apis.release.set()
            results = await asyncio.gather(sender, joined)
            assert len(held_callbacks) == 1
            held_callbacks[0]()

    for result in results:
        assert isinstance(result, httpx2.Response), result
        assert result.status_code == 200
    assert apis.posts == 1
    assert not get_data_mint._open_mint_posts


class _ApisCutAfterTheWrite(httpx2.AsyncBaseTransport):
    """apis whose connection breaks once the mint POST's body is written out."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await _body_written(request)
        raise httpx2.ReadError("connection broke before the answer")


@pytest.mark.parametrize("how", ["left", "cut"])
async def test_an_unanswered_post_past_its_ledger_window_is_told_the_short_wait(
    how: str,
) -> None:
    """A call that leaves a written POST (`left`), or whose written POST broke (`cut`),
    after its ledger slot's window ended is told `DEADLINE_RETRY_AFTER_S`, the least
    wait any unanswered mint names, since the ledger's window for the request has ended."""
    clock = FakeClock()
    deadline = CallDeadline(expires_at=60.0, clock=clock)
    held = HeldMint(request_key="k", started_at=0.0, answer_by=50.0, expires_at=-30.0)
    written = get_data_mint._WrittenOut(on_sent=None, held=held, clock=clock)
    if how == "left":
        written.mark()
        closed = asyncio.create_task(asyncio.sleep(60, httpx2.Response(200)))
        closed.cancel()
        await asyncio.wait({closed})
        post = get_data_mint._OpenPost(
            task=closed,
            written=written,
            held=held,
            started_at=0.0,
            waits_out_sync_mint=False,
        )
        refusal = post.left_unanswered(spec_id="spec", waited_s=1.0, now=clock.now)
    else:
        async with UpstreamClient(
            settings=_settings(), transport=_ApisCutAfterTheWrite()
        ) as upstream:
            refusal = await get_data_mint._send_mint(
                upstream,
                _REQUEST_BODY,
                held=held,
                spec_id="spec",
                deadline=deadline,
                admission=None,
                written=written,
            )

    assert isinstance(refusal, ToolRefusal)
    assert "elapsed_s" in (refusal.fix or {})
    assert refusal.retry_after_s == DEADLINE_RETRY_AFTER_S


async def test_the_shutdown_closes_every_open_post_before_the_client_closes() -> None:
    """At shutdown data-mcp's lifespan closes a background POST a foreground call
    joined, which kept it open past its background caller, so no POST is left running
    when the upstream client closes. The foreground call refuses, retryable."""
    apis = _ApisAnswersAfter(5.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:

        async def background(on_sent: Callable[[], None]) -> ToolResult:
            result = await get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(60.0),
                admission="background",
                on_sent=on_sent,
            )
            assert isinstance(result, ToolResult)
            return result

        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                await get_data_mint.posted_in_background(background, spec_id="spec")
                foreground = asyncio.create_task(
                    get_data_mint._post_mint(
                        upstream,
                        _REQUEST_BODY,
                        spec_id="spec",
                        settings=_settings(),
                        deadline=CallDeadline.after(60.0),
                    )
                )
                while not any(
                    post.waiting == 2 for post in get_data_mint._open_mint_posts.values()
                ):
                    await asyncio.sleep(0.01)
            assert not get_data_mint._open_mint_posts
            closed_before_the_client = apis.closed
            refused = await foreground

    assert closed_before_the_client == 1
    assert isinstance(refused, ToolResult)
    assert (refused.structured_content or {})["code"] == "service_unavailable"


@pytest.mark.parametrize("waiting", ["joined", "queued"])
async def test_the_shutdown_leaves_no_call_to_post_after_it(waiting: str) -> None:
    """At shutdown data-mcp's lifespan closes a POST whose body was not yet written out,
    which frees its ledger slot. The calls it wakes send nothing after the drain: a
    call joined to that POST (`joined`) and one queued for the slot it held (`queued`)
    each refuse `mint_not_sent`, retryable, as its sender does."""
    apis = _ApisAnswersAfter(5.0, write_after_s=5.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                sender = _post_mint_within(upstream, 5.0)
                while apis.posts == 0:
                    await asyncio.sleep(0.01)
                if waiting == "joined":
                    other = _post_mint_within(upstream, 5.0)
                    while not any(
                        post.waiting == 2 for post in get_data_mint._open_mint_posts.values()
                    ):
                        await asyncio.sleep(0.01)
                else:
                    other = _post_mint_within(upstream, 5.0, body={"input": {"spec_id": "other"}})
                    while not get_data_mint._mint_ledger._queue:
                        await asyncio.sleep(0.01)
            await asyncio.wait({sender, other}, timeout=0.5)
            posts_after_the_drain = apis.posts
            # A call that posted again waits on that POST: end it.
            other.cancel()
            ended = await asyncio.gather(sender, other, return_exceptions=True)

    assert posts_after_the_drain == 1
    for result in ended:
        assert isinstance(result, ToolResult), result
        refusal = result.structured_content or {}
        assert refusal["code"] == "service_unavailable"
        assert refusal["retry_mode"] == "retry_after_delay"
        assert "elapsed_s" not in refusal["fix"]
    assert not get_data_mint._open_mint_posts
    assert not get_data_mint._mint_ledger._held


async def test_a_call_after_the_shutdown_posts_nothing_until_the_lifespan_starts_again() -> None:
    """A call that reaches `_post_mint` after data-mcp's lifespan has shut down, before
    the next one starts, sends no POST, since the upstream client closes after the
    drain: it refuses `mint_not_sent`, retryable. Once the lifespan starts again, calls
    post."""
    apis = _ApisAnswersAfter(0.0)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            async with data_mcp_lifespan(mcp):
                pass
            refused = await _post_mint_within(upstream, 5.0)
            posts_after_the_drain = apis.posts
            async with data_mcp_lifespan(mcp):
                answered = await _post_mint_within(upstream, 5.0)

    assert posts_after_the_drain == 0
    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]
    assert isinstance(answered, httpx2.Response)
    assert answered.status_code == 200
    assert apis.posts == 1


async def test_a_background_call_whose_mint_the_drain_closes_unwritten_refuses_not_sent() -> None:
    """data-mcp's lifespan cancels a background mint whose POST was not yet written out,
    while its caller waits in `posted_in_background` and nothing cancels the caller. The
    caller refuses `mint_not_sent`, retryable, as a call made after the drain does."""
    mint_started = asyncio.Event()

    async def unwritten(on_sent: Callable[[], None]) -> ToolResult:
        del on_sent
        mint_started.set()
        await asyncio.Event().wait()
        raise AssertionError("the drain cancels the mint before it answers")

    async with data_mcp_lifespan(mcp):
        caller = asyncio.create_task(get_data_mint.posted_in_background(unwritten, spec_id="spec"))
        await mint_started.wait()
    (ended,) = await asyncio.gather(caller, return_exceptions=True)

    assert isinstance(ended, ToolResult), ended
    refusal = ended.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]


class _ApisUnwindsWhenClosed(httpx2.AsyncBaseTransport):
    """apis holding each mint POST open before its body is written out. A POST closed
    under it sets `unwinding` and ends only once `unwind` is set, however often it is
    cancelled meanwhile."""

    def __init__(self) -> None:
        self.posts = 0
        self.posted = asyncio.Event()
        self.unwinding = asyncio.Event()
        self.unwind = asyncio.Event()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        del request
        self.posts += 1
        self.posted.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.unwinding.set()
            while not self.unwind.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await self.unwind.wait()
            raise
        raise AssertionError("the POST is held until it is closed")


@pytest.mark.parametrize("late", ["background", "foreground"])
async def test_a_call_made_while_the_shutdown_unwinds_a_post_neither_joins_it_nor_posts(
    monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """data-mcp's shutdown closes a background mint whose POST is not yet written out,
    and the POST takes a while to unwind. A call of the same request made meanwhile
    refuses `mint_not_sent`, retryable, at once: a background call does not answer
    `joined` and a foreground call does not wait on the closing POST, and neither
    posts."""
    apis = _ApisUnwindsWhenClosed()
    joined = asyncio.Event()
    joined_outcome = get_data_mint._joined_outcome

    async def joining(*args: Any, **kwargs: Any) -> Any:
        joined.set()
        apis.unwind.set()
        return await joined_outcome(*args, **kwargs)

    monkeypatch.setattr(get_data_mint, "_joined_outcome", joining)
    answered: list[tuple[ToolResult | httpx2.Response, bool]] = []

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:

        def call(*, admission: Admission, on_sent: Callable[[], None] | None = None) -> Any:
            return get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                admission=admission,
                on_sent=on_sent,
            )

        def background(on_sent: Callable[[], None]) -> Any:
            return call(admission="background", on_sent=on_sent)

        async def made_while_unwinding() -> None:
            await apis.unwinding.wait()
            if late == "background":
                answer = await get_data_mint.posted_in_background(background, spec_id="spec")
            else:
                answer = await call(admission=None)
            answered.append((answer, apis.unwind.is_set()))
            apis.unwind.set()

        async with data_mcp_lifespan(mcp):
            first = asyncio.create_task(
                get_data_mint.posted_in_background(background, spec_id="spec")
            )
            await apis.posted.wait()
            second = asyncio.create_task(made_while_unwinding())
        await asyncio.gather(first, second)

    ((answer, unwound_before),) = answered
    assert isinstance(answer, ToolResult), answer
    refusal = answer.structured_content or {}
    assert refusal.get("code") == "service_unavailable", refusal
    assert refusal["retry_mode"] == "retry_after_delay"
    assert "elapsed_s" not in refusal["fix"]
    assert (joined.is_set(), unwound_before) == (False, False)
    assert apis.posts == 1


@pytest.mark.parametrize("how", ["deadline", "cancelled"])
async def test_a_post_no_call_waits_on_is_closed_when_its_sender_stops_waiting(how: str) -> None:
    """A POST outlives its sender only while another call waits on it. Alone, it is
    closed at the sender's deadline or cancellation, long before its own bound."""
    apis = _ApisAnswersAfter(_LONG_POST_BUDGET.mint_timeout_s)

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(2):
            sender = _post_mint_within(upstream, 0.4 if how == "deadline" else 5.0)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            if how == "cancelled":
                sender.cancel()
            ended = await asyncio.gather(sender, return_exceptions=True)
            closed_when_sender_ended = apis.closed

    if how == "deadline":
        assert isinstance(ended[0], ToolResult)
        assert (ended[0].structured_content or {})["code"] == "service_unavailable"
    else:
        assert isinstance(ended[0], asyncio.CancelledError)
    assert closed_when_sender_ended == 1
    assert not get_data_mint._open_mint_posts


@pytest.mark.parametrize("joiners", [1, 3])
async def test_foreground_mints_joined_to_a_background_post_never_written_out_post_once(
    joiners: int,
) -> None:
    """A background POST whose connection failed before its body went out started
    nothing in apis. The foreground calls that joined it wake together, and exactly one
    posts its own request: the others join that POST and take apis' answer to it."""
    apis = _ApisFirstPostOpen(httpx2.ConnectError("refused"))

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis, admission="background")
            foreground = [
                asyncio.ensure_future(
                    get_data_mint._post_mint(
                        upstream,
                        _REQUEST_BODY,
                        spec_id="spec",
                        settings=_settings(),
                        deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                    )
                )
                for _ in range(joiners)
            ]
            await asyncio.sleep(0.05)
            assert apis.posts == 1
            apis.answer.set()
            unsent = await open_post
            posted = await asyncio.gather(*foreground)

    assert isinstance(unsent, ToolResult)
    assert (unsent.structured_content or {})["code"] == "service_unavailable"
    assert len(posted) == joiners
    assert all(isinstance(each, httpx2.Response) and each.status_code == 200 for each in posted)
    assert apis.posts == 2
    assert not get_data_mint._open_mint_posts


@pytest.mark.parametrize("admission", ["background", "background_load"])
async def test_a_foreground_mint_joined_to_a_declined_background_post_posts_its_own(
    admission: Admission,
) -> None:
    """apis ran nothing for a background POST it declined, so the foreground call that
    joined it posts its own request once that POST has ended."""
    apis = _ApisFirstPostOpen(
        httpx2.Response(
            503,
            content=_problem_body(
                code="service_unavailable",
                retryable=True,
                constraint_id="mint_background_declined",
            ),
            headers={"Retry-After": "1"},
        )
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = await _open_post(upstream, apis, admission=admission)
            joined = asyncio.ensure_future(
                get_data_mint._post_mint(
                    upstream,
                    _REQUEST_BODY,
                    spec_id="spec",
                    settings=_settings(),
                    deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
                )
            )
            await asyncio.sleep(0.05)
            assert apis.posts == 1
            apis.answer.set()
            with pytest.raises(UpstreamError):
                await open_post
            posted = await joined

    assert isinstance(posted, httpx2.Response)
    assert posted.status_code == 200
    assert apis.posts == 2
    assert not get_data_mint._open_mint_posts


def _post_mint_as(
    upstream: UpstreamClient, *, outside: bool, admission: Admission = None
) -> asyncio.Task[httpx2.Response | ToolResult]:
    """A `_post_mint` of `_REQUEST_BODY` from an outside caller, under
    `EXTERNAL_CALL_BUDGET`, or from the harness, under the default budget, in the
    foreground or with `admission`."""
    budget = EXTERNAL_CALL_BUDGET if outside else DIRECT_CALL_BUDGET
    with use_call_budget(budget):
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                _REQUEST_BODY,
                spec_id="spec",
                settings=_settings(),
                deadline=CallDeadline.after(budget.deadline_s or _DIRECT_DEADLINE_S),
                admission=admission,
            )
        )


@pytest.mark.parametrize(
    ("open_outside", "joiner", "joins"),
    [
        (True, "harness", False),
        (True, "background", True),
        (True, "outside", True),
        (False, "harness", True),
        (False, "background", True),
        (False, "outside", True),
        (True, "load", False),
        (False, "load", True),
    ],
    ids=[
        "harness_beside_outside",
        "background_beside_outside",
        "outside_beside_outside",
        "harness_beside_harness",
        "background_beside_harness",
        "outside_beside_harness",
        "load_beside_outside",
        "load_beside_harness",
    ],
)
async def test_a_mint_joins_an_open_post_of_its_request_unless_a_harness_call_meets_an_outside_post(
    open_outside: bool, joiner: str, joins: bool
) -> None:
    """A foreground harness call for the request an outside POST is minting sends its
    own POST, so it never takes the 503 the outside POST ends in. Two calls of one class
    share one POST, an outside call joins a harness POST, and a background harness call
    joins either and answers `joined`. A background load joins as a foreground harness
    call does."""
    admissions: dict[str, Admission] = {"background": "background", "load": "background_load"}
    apis = _ApisFirstPostOpen(
        httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True))
    )

    async with UpstreamClient(settings=_settings(), transport=apis) as upstream:
        async with asyncio.timeout(5):
            open_post = _post_mint_as(upstream, outside=open_outside)
            while apis.posts == 0:
                await asyncio.sleep(0.01)
            joining = _post_mint_as(
                upstream,
                outside=joiner == "outside",
                admission=admissions.get(joiner),
            )
            await asyncio.sleep(0.05)
            posts_while_open = apis.posts
            apis.answer.set()
            ended = await asyncio.gather(open_post, joining, return_exceptions=True)

    assert isinstance(ended[0], UpstreamError)
    assert ended[0].status == 503
    assert posts_while_open == (1 if joins else 2)
    if joiner == "background":
        assert isinstance(ended[1], ToolResult)
        assert (ended[1].structured_content or {})[BACKGROUND_OUTCOME_KEY] == "joined"
    elif joins:
        assert isinstance(ended[1], UpstreamError)
        assert ended[1].status == 503
    else:
        assert isinstance(ended[1], httpx2.Response)
        assert ended[1].status_code == 200
    assert not get_data_mint._open_mint_posts


async def test_shutdown_closes_a_background_post_apis_has_not_answered() -> None:
    stored = _stored_definition()
    apis = _ApisStillMinting(stored.spec_id)

    await _background_call(apis, _StubStore(stored), answer=False)

    assert not apis.answered
    assert not _background_mints()


@pytest.mark.parametrize("supplied", [False, True], ids=["client", "supplied"])
async def test_get_data_reports_progress_during_a_polled_mint(supplied: bool) -> None:
    """A real FastMCP in-memory client wired with a `progress_handler` sees at least
    one progress notification while `get_data` polls a queued operation to done --
    proof the callback reaches `Context.report_progress` end to end, not just that
    `resolve_operation_response`'s own `on_poll` fires. The harness's in-process call
    hears the same reports through the sink it supplies (`common.service.supplied_call`)."""
    stored = _stored_definition()
    handler = _queued_handler(_operation_done(_manifest_response(spec_id=stored.spec_id)))

    progress_reports: list[tuple[float, float | None, str | None]] = []

    async def progress_handler(progress: float, total: float | None, message: str | None) -> None:
        progress_reports.append((progress, total, message))

    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            set_store(_StubStore(stored))
            if supplied:
                with supplying_call(meta=None, on_progress=progress_handler):
                    result = await mcp.call_tool("get_data", {"spec_id": stored.spec_id})
            else:
                result = await client.call_tool(
                    "get_data",
                    {"spec_id": stored.spec_id},
                    raise_on_error=False,
                    progress_handler=progress_handler,
                )

    assert result.is_error is False
    assert progress_reports, "expected at least one progress notification during the polled mint"
    assert all(total is None for _, total, _ in progress_reports)
    messages = [message for _, _, message in progress_reports]
    assert messages[0] == "Preparing the dataset (queued, 0s)"
    assert all(
        message is not None and message.startswith("Preparing the dataset (")
        for message in messages
    )


@pytest.mark.parametrize(
    ("status", "upstream_code", "detail"),
    [
        (500, "operation_failed", "operation did not complete"),
        # The id this call itself computed and just submitted comes back unknown to the
        # poll route: the operation store has no record of it at all.
        (404, "operation_not_found", "no such operation"),
    ],
)
async def test_202_operation_that_fails_refuses_with_the_upstream_code(
    status: int, upstream_code: str, detail: str
) -> None:
    stored = _stored_definition()
    poll = httpx2.Response(
        status, content=_problem_body(code=upstream_code, retryable=False, detail=detail)
    )

    result = await _call_get_data(
        _queued_handler(poll), _StubStore(stored), {"spec_id": stored.spec_id}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["upstream_code"] == upstream_code


async def test_202_operation_still_running_at_the_poll_reserve_refuses_retryably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mint POST that returns 202 with only the poll reserve of the call deadline
    left refuses on the first check, without polling: deterministic, and the same
    refusal a real, much longer-running operation eventually hits.
    """
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            clock.now += 165.0 - 30.0
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "pending",
                        "poll": _OPERATION_POLL_PATH,
                        "retry_after_ms": 1500,
                    }
                },
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "operation_still_processing"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["operation_id"] == _OPERATION_ID


async def test_a_202_hands_the_poll_the_calls_own_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The poll reads the same deadline the mint POST ran under, so a POST that ran
    long leaves the poll correspondingly less, never a fresh budget."""
    captured: dict[str, object] = {}

    async def _fake_resolve_operation_response(
        *,
        client: object,
        submit_payload: object,
        deadline: CallDeadline,
        poll_interval_s: float,
        on_poll: object = None,
        raise_upstream_error: bool = False,
    ) -> object:
        captured["deadline"] = deadline
        return ResolvedOperation(
            manifest_payload={"content_version": "cv_1", "definition": {"spec_id": "spec_x"}},
            operation_id=_OPERATION_ID,
            poll_attempts=0,
            elapsed_s=0.0,
        )

    monkeypatch.setattr(
        get_data_mint, "resolve_operation_response", _fake_resolve_operation_response
    )
    response = httpx2.Response(
        202,
        json={"operation": {"operation_id": _OPERATION_ID, "status": "pending"}},
    )
    deadline = CallDeadline.after(40.0)

    result = await get_data_mint._mint_payload_or_refusal(
        response, client=object(), settings=Settings(), deadline=deadline
    )

    assert not isinstance(result, ToolResult)
    assert captured["deadline"] is deadline


# Definition store refusals


async def test_store_miss_refuses_definition_not_held() -> None:
    """A store miss attempts a sidecar-free registry fallback (see the tests in the
    "Registry fallback on a store miss" section below) before refusing. This pins the
    end-to-end outcome when the registry misses too: `definition_not_held`, not
    `upstream_error`, reached only after that one upstream call.
    """
    spec_id = "spec_" + "a" * 32

    handler = _mint_only_handler(404, content=_problem_body(code="spec_not_found", retryable=False))

    result = await _call_get_data(handler, _StubStore(None), {"spec_id": spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "definition_not_held"


async def test_unreachable_store_refuses_service_unavailable_distinct_from_not_held() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no upstream call expected when the store is unreachable")

    result = await _call_get_data(handler, _FailingGetStore(), {"spec_id": "spec_" + "a" * 32})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["code"] != "definition_not_held"
    assert result.structured_content["retry_mode"] == "retry_after_delay"


async def test_identity_mismatch_refuses_capability_unavailable() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no upstream call expected on an identity mismatch")

    result = await _call_get_data(handler, _MismatchStore(), {"spec_id": "spec_" + "a" * 32})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "capability_unavailable"
    assert result.structured_content["retry_mode"] == "do_not_retry"


# Registry fallback on a store miss


async def test_registry_fallback_serves_a_definition_store_never_held() -> None:
    """A `spec_id` this process's store never saw can still be served straight from
    apis' own permanent registry: the platform contract's `definition_not_held` means
    "held by neither store nor registry", not "held by neither store nor a sidecar this
    call carried" -- so a store miss alone must not refuse before trying the registry.
    """
    spec_id = "spec_" + "c" * 32
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(None), {"spec_id": spec_id})

    assert result.is_error is False
    assert len(requests) == 1
    # No `definition` sidecar -- that's what lets `mint_spec_id` serve this id straight
    # from its own registry rather than raising `spec_not_found` for a request it can't
    # trust to reconstruct the identity itself.
    assert "definition" not in requests[0]["input"]


async def test_registry_fallback_reports_no_dropped_roles() -> None:
    """The registry-fallback path has no base identity to diff a scope override against
    (see `get_data`'s own comment), so it never claims a role was dropped -- even when the
    served manifest's own identity would, under the normal stored-definition path, have
    shown one.
    """
    spec_id = "spec_" + "e" * 32

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Togo", "country/TGO")]},
            )
        if request.url.path == "/api/datasets":
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=spec_id,
                    entities={"provider": ["country/FRA"], "recipient": ["country/TGO"]},
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(None),
        {"spec_id": spec_id, "scope": {"entities": {"recipient": ["Togo"]}}},
    )

    assert result.is_error is False
    assert "did not restate" not in text_of(result)


# Mint upstream failure


async def _body_written(request: httpx2.Request) -> None:
    """Report `request`'s body written out to its trace extension, as httpcore does
    before a read can time out or break."""
    await _body_write_events(request, "started", "complete")


async def _body_write_events(request: httpx2.Request, *stages: str) -> None:
    """Report each of `stages` of `request`'s body write (`started`, `complete`) to its
    trace extension, as httpcore does."""
    trace = request.extensions.get("trace")
    if trace is not None:
        for stage in stages:
            await trace(f"http11.send_request_body.{stage}", {"request": request})


async def test_mint_transport_failure_becomes_a_refusal() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["retry_mode"] == "retry_after_delay"


async def test_upstream_invalid_role_ref_pointer_matches_the_local_entities_convention() -> None:
    """A locally-rejected name and an upstream-rejected role both point at
    `/scope/entities/{role}` -- this tool's own argument path -- rather than
    leaking apis' `/input`-wrapped wire envelope. The rendered message agrees
    with the structured `fix.pointer`: `request_invalid`'s factory embeds the
    pointer inline in `message`, so both come from the same rebase call rather
    than naming two different paths for the same mistake.
    """
    stored = _stored_definition()

    handler = _mint_only_handler(
        422,
        content=_problem_body(
            code="invalid_role_ref",
            retryable=False,
            issues=[
                {
                    "pointer": "/input/scope/entities/recipient",
                    "member": "recipient",
                    "axis": "recipient",
                }
            ],
        ),
    )

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert result.structured_content["fix"]["problems"][0].startswith("scope.entities.recipient: ")
    assert "/scope/entities/recipient" in text_of(result)
    assert "/input/scope/entities/" not in text_of(result)


_UNIT_ISSUE_DETAIL = (
    "facet axis 'unit' is unbound, no default policy is declared, and no "
    "probed candidate has any observations"
)
# The platform sends each issue's own code and detail.
_FACET_REFUSAL: dict[str, Any] = {
    "retryable": False,
    "detail": "one or more facet axes could not be resolved",
    "issues": [
        {
            "pointer": "/facets/unit",
            "axis": "unit",
            "code": "default_facet_undefined",
            "detail": _UNIT_ISSUE_DETAIL,
        }
    ],
}


@pytest.mark.parametrize("path", ["sync", "polled"])
async def test_a_refused_mint_names_the_spec_and_places_it_was_minting(path: str) -> None:
    """`default_facet_undefined` relays apis' detail and retryable flag as sent, and
    adds only what get_data was asking for: the spec_id and the places it bound. The same
    holds when the mint ran as a 202 operation and its poll reports the refusal."""
    stored = _stored_definition(entities={"observationAbout": ["africa"]})

    if path == "sync":
        handler = _mint_only_handler(
            422, content=_problem_body(code="default_facet_undefined", **_FACET_REFUSAL)
        )
    else:
        poll = httpx2.Response(
            500,
            content=_problem_body(
                code="operation_failed", cause={"code": "default_facet_undefined"}, **_FACET_REFUSAL
            ),
        )
        handler = _queued_handler(poll)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "default_facet_undefined"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    assert result.structured_content["fix"] == {
        "issues": [
            {
                "axis": "unit",
                "alternatives": [],
                "truncated": False,
                "code": "default_facet_undefined",
                "detail": _UNIT_ISSUE_DETAIL,
            }
        ],
        "detail": "one or more facet axes could not be resolved",
        "retryable": False,
        "spec_id": stored.spec_id,
        "entities": {"observationAbout": ["africa"]},
    }
    assert result.structured_content["message"] == (
        f"The platform refused {stored.spec_id} for 1 place. One or more facet axes could"
        " not be resolved. Facet axis 'unit' is unbound, no default policy is declared, and"
        " no probed candidate has any observations. Repeating the request will not help."
    )


# Resolve upstream failure -- `resolve_entities` deliberately lets `UpstreamError`
# propagate uncaught (see its own docstring); these prove `get_data` itself catches it
# rather than letting it escape as a bare exception with none of this module's refusal
# fields.


async def test_resolve_service_unavailable_refuses_rather_than_raising() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                503,
                content=_problem_body(
                    code="service_unavailable", retryable=True, detail="graph is degraded"
                ),
            )
        raise AssertionError("mint should not be reached when resolve fails upstream")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"


async def test_resolve_unrecognised_status_refuses_rather_than_raising() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(200, json={"results": [{"status": "something_new"}]})
        raise AssertionError(
            "mint should not be reached when resolve returns an unrecognised status"
        )

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


async def test_resolve_response_missing_results_key_refuses_rather_than_raising() -> None:
    """A 2xx body missing `results` fails `ResolveResponse` validation, which the resolve
    guard must catch rather than let escape as a raw exception with none of this module's
    refusal fields.
    """
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(200, json={})
        raise AssertionError("mint should not be reached when resolve's body is unusable")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


async def test_resolve_response_wrongly_typed_nested_value_refuses_rather_than_raising() -> None:
    """A 2xx body whose `entity` is a string rather than a mapping fails `ResolveResponse`
    validation, which the resolve guard must also catch.
    """
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200, json={"results": [{"status": "resolved", "entity": "not-a-mapping"}]}
            )
        raise AssertionError("mint should not be reached when resolve's body is unusable")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


# Entity resolution outcomes, each with role present


async def test_ambiguous_entity_refuses_with_the_role_present() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={
                    "results": [
                        resolve_result(
                            "Georgia",
                            "ambiguous",
                            candidates=[
                                {"ref": "geoId/13", "label": "Georgia", "kind": "place_other"}
                            ],
                        )
                    ]
                },
            )
        raise AssertionError("mint should not be reached on an ambiguous entity")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Georgia"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "entity_ambiguous"
    assert result.structured_content["fix"]["role"] == "recipient"


async def test_ambiguous_entity_candidates_each_carry_their_own_type() -> None:
    """A candidate list of bare dcids -- no `type` per entry -- fails this test: the model
    can't tell a US state (`geoId/13`) from the country (`country/GEO`) by dcid alone, so
    `entity_ambiguous` names every candidate's type, not just its dcid and label.
    """
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={
                    "results": [
                        resolve_result(
                            "Georgia",
                            "ambiguous",
                            candidates=[
                                {"ref": "geoId/13", "label": "Georgia", "kind": "place_other"},
                                {"ref": "country/GEO", "label": "Georgia", "kind": "country"},
                            ],
                        )
                    ]
                },
            )
        raise AssertionError("mint should not be reached on an ambiguous entity")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Georgia"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    candidates = result.structured_content["fix"]["candidates"]
    assert {c["dcid"]: c["type"] for c in candidates} == {
        "geoId/13": "place_other",
        "country/GEO": "country",
    }


async def test_not_found_entity_refuses_with_the_role_present() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200, json={"results": [resolve_result("Nowhereland", "not_found", near_matches=[])]}
            )
        raise AssertionError("mint should not be reached on a not_found entity")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Nowhereland"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "entity_not_found"
    assert result.structured_content["fix"]["role"] == "recipient"
    assert result.structured_content["fix"]["had_near_matches"] is False


async def test_not_held_entity_refuses_entity_not_found_with_a_distinct_detail() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={
                    "results": [
                        resolve_result(
                            "Andorra",
                            "not_held",
                            entity={"ref": "country/AND", "label": "Andorra", "kind": None},
                        )
                    ]
                },
            )
        raise AssertionError("mint should not be reached on a not_held entity")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Andorra"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "entity_not_found"
    assert result.structured_content["fix"]["role"] == "recipient"
    # Distinct from a genuine miss: `near_matches` reads the same as a
    # not_found refusal, but `not_held` is the machine-readable
    # discriminator. The door names no kind for it, so none is stated.
    assert result.structured_content["fix"]["not_held"] is True
    assert "entity_type" not in result.structured_content["fix"]


async def test_an_organisation_resolves_into_scope() -> None:
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [resolved_result("World Bank", "WorldBank", "organisation")]},
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(spec_id=stored.spec_id, entities={"donor": ["WorldBank"]}),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"donor": ["World Bank"]}}},
    )

    assert result.is_error is False
    assert requests[0]["input"]["scope"]["entities"] == {"donor": ["WorldBank"]}


async def test_invalid_name_refuses_request_invalid_with_the_role_in_the_pointer() -> None:
    stored = _stored_definition()

    def handler(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a blank name needs no upstream call at all")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["   "]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert result.structured_content["fix"]["problems"][0].startswith("scope.entities.recipient: ")


# Partial region membership


async def test_region_expansion_reaches_the_mint_call_as_member_dcids_only() -> None:
    """Nothing else asserts what `input.scope.entities` carries on the wire for a resolved
    region: this proves member dcids reach the mint call, and neither the region's own name
    nor any m49/wikidataId container id ever does.
    """
    stored = _stored_definition(entities={"recipient": ["country/KEN"]})
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={
                    "results": [
                        members_result(
                            "Sub-Saharan Africa",
                            "undata-geo/G00134000",
                            "subregion",
                            [("country/KEN", "Kenya"), ("country/NGA", "Nigeria")],
                        )
                    ]
                },
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["country/KEN", "country/NGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Sub-Saharan Africa"]}}},
    )

    assert result.is_error is False
    wire_entities = requests[0]["input"]["scope"]["entities"]
    assert wire_entities == {"recipient": ["country/KEN", "country/NGA"]}
    wire_text = json.dumps(wire_entities)
    assert "Sub-Saharan Africa" not in wire_text
    assert "m49/" not in wire_text


# dcid passthrough: how a caller answers this tool's own `entity_ambiguous` refusal


@pytest.mark.parametrize(
    ("entity", "dcid"),
    [
        ("dcid:country/GEO", "country/GEO"),
        ("dcid:geoId/13", "geoId/13"),
        # An unmarked namespaced dcid, as digests and recall entries show one.
        ("country/KEN", "country/KEN"),
        (" geoId/13 ", "geoId/13"),
        ("dcid:wikidataId/Q30", "wikidataId/Q30"),
        # Bare dcids carry no `/`: a group, a region and an organisation.
        ("dcid:GroupOfSeven", "GroupOfSeven"),
        ("dcid:africa", "africa"),
        ("dcid:WorldBank", "WorldBank"),
        (" dcid: undata-geo/G00406000 ", "undata-geo/G00406000"),
    ],
)
async def test_a_dcid_skips_resolution_and_reaches_mint_bare(entity: str, dcid: str) -> None:
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            raise AssertionError("a dcid needs no resolve call")
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(spec_id=stored.spec_id, entities={"recipient": [dcid]}),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": [entity]}}},
    )

    assert result.is_error is False
    assert requests[0]["input"]["scope"]["entities"] == {"recipient": [dcid]}


async def test_marked_dcid_mixes_with_a_resolved_name_in_the_same_role() -> None:
    stored = _stored_definition()
    resolve_texts: list[str] = []
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            texts = json.loads(request.content)["texts"]
            resolve_texts.extend(texts)
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Togo", "country/TGO") for _ in texts]},
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["GroupOfSeven", "country/TGO"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {
            "spec_id": stored.spec_id,
            "scope": {"entities": {"recipient": ["dcid:GroupOfSeven", "Togo"]}},
        },
    )

    assert result.is_error is False
    # Only the name reaches the resolve door -- the dcid never does.
    assert resolve_texts == ["Togo"]
    assert requests[0]["input"]["scope"]["entities"]["recipient"] == ["GroupOfSeven", "country/TGO"]


async def test_an_ambiguous_candidate_passed_back_as_offered_reaches_mint_as_its_dcid() -> None:
    """The round trip the marker exists for: the refusal's `entity` for a bare-dcid candidate,
    passed back unchanged, mints that dcid and is never resolved again."""
    stored = _stored_definition()
    resolve_texts: list[str] = []
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            texts = json.loads(request.content)["texts"]
            resolve_texts.extend(texts)
            candidates = [
                {"ref": "GroupOfSeven", "label": "Group of Seven", "kind": "group"},
                {"ref": "country/GMB", "label": "Gambia", "kind": "country"},
            ]
            return httpx2.Response(
                200, json={"results": [resolve_result("G", "ambiguous", candidates=candidates)]}
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["GroupOfSeven"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    refused = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["G"]}}},
    )
    assert refused.structured_content is not None
    offered = refused.structured_content["fix"]["candidates"][0]["entity"]
    assert offered in text_of(refused)

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": [offered]}}},
    )

    assert result.is_error is False
    assert resolve_texts == ["G"]
    assert requests[0]["input"]["scope"]["entities"] == {"recipient": ["GroupOfSeven"]}


@pytest.mark.parametrize("entity", ["dcid:", " dcid:  "])
async def test_a_marker_with_no_dcid_is_refused_before_any_call(entity: str) -> None:
    stored = _stored_definition()
    calls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        return httpx2.Response(500)

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": [entity]}}},
    )

    assert result.is_error is True
    assert calls == []


async def test_slash_containing_spoken_name_is_resolved_not_treated_as_dcid_passthrough() -> None:
    """`Congo/Brazzaville` and `Bosnia/Herzegovina` are the standard spoken disambiguation for
    those countries -- exactly what a caller types, not a dcid the resolve door handed back.
    A capitalized segment before the slash means the value is a name to resolve, never a
    passthrough dcid.
    """
    stored = _stored_definition()
    resolve_texts: list[str] = []
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            texts = json.loads(request.content)["texts"]
            resolve_texts.extend(texts)
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Congo", "country/COG") for _ in texts]},
            )
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["country/COG", "country/BIH"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {
            "spec_id": stored.spec_id,
            "scope": {"entities": {"recipient": ["Congo/Brazzaville", "Bosnia/Herzegovina"]}},
        },
    )

    assert result.is_error is False
    # Both slash-containing names reach the resolve door as names -- neither
    # skips straight to mint as a passthrough dcid.
    assert resolve_texts == ["Congo/Brazzaville", "Bosnia/Herzegovina"]


# Duplicate dcid dedup


async def test_duplicate_dcids_across_a_region_and_its_member_are_deduped_before_the_wire() -> None:
    """`{"recipient": ["Sub-Saharan Africa", "Kenya"]}` appends `country/KEN` once from the
    region expansion and again from the individual resolve; upstream preserves this list
    verbatim into the hashed identity document, so an undeduped list would mint two
    different spec_ids for the same logical question depending on phrasing.
    """
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            texts = json.loads(request.content)["texts"]
            results = []
            for text in texts:
                if text == "Sub-Saharan Africa":
                    results.append(
                        members_result(
                            "Sub-Saharan Africa",
                            "undata-geo/G00134000",
                            "subregion",
                            [("country/KEN", "Kenya"), ("country/NGA", "Nigeria")],
                        )
                    )
                elif text == "Kenya":
                    results.append(resolved_result("Kenya", "country/KEN"))
                else:
                    raise AssertionError(f"unexpected resolve text {text!r}")
            return httpx2.Response(200, json={"results": results})
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"recipient": ["country/KEN", "country/NGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {
            "spec_id": stored.spec_id,
            "scope": {"entities": {"recipient": ["Sub-Saharan Africa", "Kenya"]}},
        },
    )

    assert result.is_error is False
    assert requests[0]["input"]["scope"]["entities"]["recipient"] == ["country/KEN", "country/NGA"]
    # The harness labels the card's places by the names this call resolved.
    assert result.structured_content is not None
    assert result.structured_content["entity_labels"] == {
        "country/KEN": "Kenya",
        "country/NGA": "Nigeria",
    }


# Dropped-role notes


async def test_dropping_a_role_is_named_in_the_acknowledgement() -> None:
    stored = _stored_definition(
        entities={"origin": ["country/FRA"], "destination": ["country/TGO"]}
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Togo", "country/TGO")]},
            )
        if request.url.path == "/api/datasets":
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=stored.spec_id, entities={"destination": ["country/TGO"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"destination": ["Togo"]}}},
    )

    assert result.is_error is False
    assert (
        "Note: this call's entities did not restate the providers the definition named,"
        " so the new definition covers every provider."
    ) in text_of(result).split("\n\n")


async def test_an_open_role_the_scope_leaves_out_is_not_named_dropped() -> None:
    # The open origin stays open under a scope that binds only the destination.
    stored = _stored_definition(entities={"destination": ["country/NGA"]}, open_roles=["origin"])

    handler = _mint_only_handler(
        200, _manifest_response(spec_id=stored.spec_id, entities={"destination": ["country/GHA"]})
    )

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"destination": ["dcid:country/GHA"]}}},
    )

    assert result.is_error is False
    assert "did not restate" not in text_of(result)


async def test_explicit_empty_entities_map_does_not_warn_and_clears_entities() -> None:
    stored = _stored_definition(
        entities={"provider": ["country/FRA"], "recipient": ["country/TGO"]}
    )
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            requests.append(json.loads(request.content))
            return httpx2.Response(
                200, json=_manifest_response(spec_id=stored.spec_id, entities={})
            )
        raise AssertionError("an empty entities map needs no resolve call")

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "scope": {"entities": {}}}
    )

    assert result.is_error is False
    assert "did not restate" not in text_of(result)
    assert requests[0]["input"]["scope"]["entities"] == {}


# Re-mint identity


async def test_remint_returns_the_manifests_own_spec_id_never_the_argument() -> None:
    stored = _stored_definition()
    new_identity = _identity_doc(entities={"recipient": ["country/UGA"]})
    new_spec_id = spec_id_for(canonicalize(new_identity))

    handler = _mint_only_handler(
        200, _manifest_response(spec_id=new_spec_id, entities={"recipient": ["country/UGA"]})
    )

    result = await _call_get_data(handler, _RecordingStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert _frame_ref(result)["spec_id"] == new_spec_id
    assert result.structured_content is not None
    assert result.structured_content["definition"]["spec_id"] == new_spec_id


# Re-mint persistence: the new definition has to be readable by a later `get_data` call


async def test_remint_persists_the_new_definition_and_a_second_call_reads_it() -> None:
    """The digest hands the model a spec_id it just told it to use for downstream tools --
    including a later `get_data` call. Without persisting the re-minted definition, that
    later call would refuse `definition_not_held` even though this deployment's own upstream
    registry now holds the id, which is exactly what this test proves doesn't happen.
    """
    stored = _stored_definition()
    new_identity = _identity_doc(entities={"recipient": ["country/UGA"]})
    new_spec_id = spec_id_for(canonicalize(new_identity))
    store = _RecordingStore(stored)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [resolved_result("Uganda", "country/UGA")]},
            )
        if request.url.path == "/api/datasets":
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=new_spec_id, entities={"recipient": ["country/UGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        store,
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is False
    assert len(store.put_calls) == 1
    persisted = store.put_calls[0]
    assert persisted.spec_id == new_spec_id
    assert json.loads(persisted.canonical_bytes) == new_identity

    def second_handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=new_spec_id, entities={"recipient": ["country/UGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    second_result = await _call_get_data(second_handler, store, {"spec_id": new_spec_id})

    # A store miss on `new_spec_id` would refuse `definition_not_held` instead of reaching
    # the mint call at all -- `is_error is False` here is only possible because the store
    # `.get()` above found what the first call persisted.
    assert second_result.is_error is False


async def test_remint_with_no_scope_change_never_writes_to_the_store() -> None:
    """When the mint route hands back the same spec_id the call was made with, nothing
    re-minted -- the base definition is already registered, so a write here would be pure
    overhead and would trip `_StubStore`'s own guard in every other test in this module.
    """
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id)),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False


async def test_remint_persist_failure_still_returns_the_result_with_a_warning() -> None:
    """The mint already ran (and can take up to 125 seconds); a store outage on the write
    that follows shouldn't throw that away. The call still succeeds, but the digest must not
    claim the returned id is safely reusable when it might not be -- that would tell the model
    something untrue about a later `get_data` call against this same id.
    """
    stored = _stored_definition()
    new_identity = _identity_doc(entities={"recipient": ["country/UGA"]})
    new_spec_id = spec_id_for(canonicalize(new_identity))

    handler = _mint_only_handler(
        200, _manifest_response(spec_id=new_spec_id, entities={"recipient": ["country/UGA"]})
    )

    result = await _call_get_data(handler, _PutFailsStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert _frame_ref(result)["spec_id"] == new_spec_id
    assert "could not confirm that the definition store holds it" in text_of(result)


async def test_remint_persist_past_its_deadline_reserve_degrades_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The write above must finish with `CallBudget.post_mint_reserve_s` (30s) of the call deadline
    left. A write that outruns that bound degrades like a store outage does, and the
    frame fetch after it still gets the 30s."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    new_identity = _identity_doc(entities={"recipient": ["country/UGA"]})
    new_spec_id = spec_id_for(canonicalize(new_identity))
    frame_remaining: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            # Leaves 30.05s of the 165s deadline: 0.05s past the 30s the write must
            # finish with.
            clock.now += 134.95
            return httpx2.Response(
                200,
                json=_manifest_response(
                    spec_id=new_spec_id, entities={"recipient": ["country/UGA"]}
                ),
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    async def materialise(
        *, manifest: Manifest, deadline: CallDeadline, **_: Any
    ) -> MaterialisationOutcome:
        frame_remaining.append(deadline.remaining())
        return MaterialisationOutcome(
            status="registered", attempts=1, frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    result = await _call_get_data(handler, _SlowPutStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert _frame_ref(result)["spec_id"] == new_spec_id
    assert "could not confirm that the definition store holds it" in text_of(result)
    assert frame_remaining == [pytest.approx(30.05, abs=0.01)]


async def test_an_unconfirmed_frame_store_write_returns_the_digest_without_a_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    handler = _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id))

    async def materialise(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="degraded",
            attempts=1,
            degraded_reason="store_write",
            role_keys=("observationAbout",),
            stat_var_count=1,
            frame_ref=mint_pair(manifest),
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"]["spec_id"] == stored.spec_id
    assert result.structured_content["role_keys"] == ["observationAbout"]
    assert MOVES_META_KEY not in (result.meta or {})
    assert DEGRADED_FRAME_NOTE not in text_of(result)


async def test_the_result_reports_the_frames_role_keys_and_stat_var_count_beside_the_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()
    role_keys = ("financingProvider", "financingRecipient", "stat_var_crsPurpose")

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            response = _manifest_response(spec_id=stored.spec_id)
            response["coverage"]["dimensions"] = [
                {"count": 1, "label": "financingProvider", "axis": "origin"},
                {"count": 2, "label": "financingRecipient", "axis": "destination"},
                {"count": 1, "label": "years"},
            ]
            return httpx2.Response(200, json=response)
        raise AssertionError(f"unexpected call to {request.url.path}")

    async def materialise(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="registered",
            attempts=1,
            role_keys=role_keys,
            stat_var_count=461,
            frame_ref=mint_pair(manifest),
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["role_keys"] == list(role_keys)
    assert result.structured_content["stat_var_count"] == 461
    manifest = strip_manifest(result.structured_content)
    assert [(d.label, d.axis) for d in manifest.coverage.dimensions] == [
        ("financingProvider", "origin"),
        ("financingRecipient", "destination"),
        ("years", None),
    ]


async def test_the_result_states_no_frame_shape_when_the_frame_was_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    handler = _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id))

    async def materialise(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="degraded", attempts=3, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert result.structured_content is not None
    assert "role_keys" not in result.structured_content
    assert "stat_var_count" not in result.structured_content


def _stat_var_entries(count: int) -> list[dict[str, Any]]:
    """`count` `trace.resolved_stat_vars` entries shaped as apis writes them."""
    prefix = "dcid:Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSPurposeCode"
    return [
        {
            "ref": f"{prefix}{index:05d}_Nominal",
            "roles": ["financingProvider", "financingRecipient"],
            "observation_count": index % 2,
        }
        for index in range(count)
    ]


@pytest.mark.parametrize(
    ("member_count", "omitted"),
    [
        (MAX_LISTED_STAT_VARS, False),
        (MAX_LISTED_STAT_VARS + 1, True),
        # The Kenya development finance family whose whole list overran one result.
        (6_310, True),
    ],
)
async def test_a_long_stat_var_list_is_left_out_of_the_result_and_read_back_whole(
    member_count: int, omitted: bool
) -> None:
    stored = _stored_definition()
    response = _manifest_response(spec_id=stored.spec_id)
    response["trace"] = {"family_member_count": member_count}
    response["trace"]["resolved_stat_vars"] = _stat_var_entries(member_count)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=response)
        if request.url.path == f"/api/datasets/{stored.spec_id}/cv_1":
            return httpx2.Response(200, json=response)
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    structured = result.structured_content
    assert structured is not None
    assert structured["trace"]["family_member_count"] == member_count
    assert ("resolved_stat_vars" in structured["trace"]) is not omitted
    assert structured.get(STAT_VARS_OMITTED_KEY) == (member_count if omitted else None)
    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        restored = await with_stat_var_list(structured)
    assert restored["trace"]["resolved_stat_vars"] == response["trace"]["resolved_stat_vars"]
    assert STAT_VARS_OMITTED_KEY not in restored


@pytest.mark.parametrize(
    ("bilateral", "omitted"), [(MAX_LISTED_STAT_VARS - 16, False), (6_310, True)]
)
async def test_a_composite_s_long_member_lists_are_left_out_of_the_result_and_read_back_whole(
    bilateral: int, omitted: bool
) -> None:
    stored = _stored_definition()
    response = _manifest_response(spec_id=stored.spec_id)
    members = [entry["ref"] for entry in _stat_var_entries(bilateral + 16)]
    response["trace"] = {
        "components": [
            {"role": "bilateral", "periods": [[2011, 2024]], "stat_vars": members[:bilateral]},
            {"role": "imputed", "periods": [[2011, 2024]], "stat_vars": members[bilateral:]},
        ]
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path in ("/api/datasets", f"/api/datasets/{stored.spec_id}/cv_1"):
            return httpx2.Response(200, json=response)
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    structured = result.structured_content
    assert structured is not None
    listed = [len(c["stat_vars"]) for c in structured["trace"]["components"]]
    assert listed == ([0, 0] if omitted else [bilateral, 16])
    assert structured.get(COMPONENT_STAT_VARS_OMITTED_KEY) == (bilateral + 16 if omitted else None)
    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        restored = await with_stat_var_list(structured)
    assert restored["trace"]["components"] == response["trace"]["components"]
    assert COMPONENT_STAT_VARS_OMITTED_KEY not in restored


async def test_a_snapshot_listing_other_stat_vars_than_the_result_left_out_is_refused() -> None:
    result = {
        "definition": {"spec_id": "spec_" + "a" * 32},
        "content_version": "cv_1",
        "trace": {},
        STAT_VARS_OMITTED_KEY: 300,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"trace": {"resolved_stat_vars": _stat_var_entries(299)}})

    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(ResourceError):
            await with_stat_var_list(result)


async def test_remint_identity_mismatch_refuses_rather_than_serving_an_unverified_definition() -> (
    None
):
    """The mint route's own manifest carries an identity that doesn't hash to the spec_id it
    claims -- the same corruption/spoofing check `search/tool.py` already applies on its own
    write path, applied here before this call ever persists or serves the re-minted result.
    """
    stored = _stored_definition()
    tampered_spec_id = "spec_" + "7" * 32

    handler = _mint_only_handler(
        200, _manifest_response(spec_id=tampered_spec_id, entities={"recipient": ["country/UGA"]})
    )

    result = await _call_get_data(handler, _RecordingStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "capability_unavailable"


# Content blocks on a successful mint


async def test_a_successful_mint_returns_one_text_block_and_names_the_frame_in_meta() -> None:
    """The digest is the one content block; the frame is named in `_meta`, which the
    public parent prints as the frame line."""
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id)),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False
    assert [type(block) for block in result.content] == [TextContent]
    assert _frame_ref(result) == {"spec_id": stored.spec_id, "content_version": "cv_1"}


async def test_a_sibling_rendering_is_left_out_of_the_manifest() -> None:
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, _manifest_response_with_two_artifacts(spec_id=stored.spec_id)),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False
    assert result.structured_content is not None
    requested = "sha256:" + "1" * 64
    assert [a["artifact_digest"] for a in result.structured_content["artifacts"]] == [requested]


async def test_no_content_block_carries_a_signed_url() -> None:
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, _manifest_response_with_two_artifacts(spec_id=stored.spec_id)),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False
    for block in result.content:
        dumped = json.dumps(block.model_dump(mode="json"))
        assert "/links/should-not-leak" not in dumped


# No artifact URL leaks


async def test_no_artifact_url_leaks_anywhere_in_the_result() -> None:
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id)),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False
    dumped_structured = json.dumps(result.structured_content)
    assert "/links/should-not-leak" not in dumped_structured
    for block in result.content:
        assert "/links/should-not-leak" not in json.dumps(block.model_dump(mode="json"))


# Unusable mint responses


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        # `httpx2.Response.json()` raises `UnicodeDecodeError` on invalid UTF-8, a
        # `ValueError` sibling of `json.JSONDecodeError` and not a subclass, so a bare
        # `except json.JSONDecodeError` lets this escape uncaught.
        b"\xff\xfe\x00invalid utf8 \xff",
    ],
    ids=["non-json", "invalid-utf8"],
)
async def test_an_unreadable_mint_response_refuses_rather_than_raising(content: bytes) -> None:
    stored = _stored_definition()

    result = await _call_get_data(
        _mint_only_handler(200, content=content), _StubStore(stored), {"spec_id": stored.spec_id}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    assert "upstream_code" not in result.structured_content


async def test_malformed_artifact_refuses_without_leaking_its_signed_url() -> None:
    """A malformed artifact fails validation before `strip_manifest` ever gets to drop its
    signed `url` -- pydantic-core's default error rendering embeds the raw, un-stripped input
    for the failing field, so a naive `str(exc)` would put that URL into both the refusal
    message (`content`) and the structured `fix.detail` (`structured_content`). This is the
    same signed URL the success path already proves never leaks, in
    `test_no_artifact_url_leaks_anywhere_in_the_result`.

    The artifact below carries only its signed `url`, missing every other required field:
    with more keys present, pydantic-core's own truncation of the `input_value` repr in
    `str(exc)` would cut the URL short before it reaches this test's full-string match,
    understating the leak rather than reproducing it in full.
    """
    stored = _stored_definition()
    malformed_response = _manifest_response(spec_id=stored.spec_id)
    malformed_response["artifacts"] = [{"url": "/links/should-not-leak"}]

    result = await _call_get_data(
        _mint_only_handler(200, malformed_response),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    dumped_structured = json.dumps(result.structured_content)
    assert "/links/should-not-leak" not in text_of(result)
    assert "/links/should-not-leak" not in dumped_structured


# Region resolved with no confirmed members


async def test_region_with_no_confirmed_members_refuses_entity_not_found() -> None:
    stored = _stored_definition()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            return httpx2.Response(
                200,
                json={"results": [members_result("Micronesia", "micronesia", "subregion", [])]},
            )
        raise AssertionError("mint should not be reached when no member is confirmed")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Micronesia"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "entity_not_found"
    assert result.structured_content["fix"]["role"] == "recipient"
    assert result.structured_content["fix"]["not_held"] is True
    assert result.structured_content["fix"]["entity_type"] == "subregion"


# Local argument validation: every input cap


async def test_too_many_roles_is_rejected_locally() -> None:
    entities = {f"role{i}": ["x"] for i in range(9)}
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_data",
            {"spec_id": "spec_" + "a" * 32, "scope": {"entities": entities}},
            raise_on_error=False,
        )

    assert result.is_error is True


async def test_too_many_entity_names_summed_is_rejected_locally() -> None:
    entities = {"recipient": [f"Country{i}" for i in range(51)]}
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_data",
            {"spec_id": "spec_" + "a" * 32, "scope": {"entities": entities}},
            raise_on_error=False,
        )

    assert result.is_error is True


async def test_overlength_entity_name_is_rejected_locally() -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_data",
            {"spec_id": "spec_" + "a" * 32, "scope": {"entities": {"recipient": ["x" * 201]}}},
            raise_on_error=False,
        )

    assert result.is_error is True


async def test_empty_entity_name_is_rejected_locally() -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_data",
            {"spec_id": "spec_" + "a" * 32, "scope": {"entities": {"recipient": [""]}}},
            raise_on_error=False,
        )

    assert result.is_error is True


@pytest.mark.parametrize("spec_id", ["not-a-spec-id", "spec_short"])
async def test_a_malformed_spec_id_is_rejected_locally(spec_id: str) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("get_data", {"spec_id": spec_id}, raise_on_error=False)

    assert result.is_error is True


async def test_unforeseen_scope_field_is_rejected_locally() -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_data",
            {"spec_id": "spec_" + "a" * 32, "scope": {"groupby": ["recipient"]}},
            raise_on_error=False,
        )

    assert result.is_error is True


# The mint input: the spec_id and its stored definition.


def _described_identity_doc(
    *,
    entities: dict[str, list[str]] | None = None,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "entities": entities if entities is not None else {"observationAbout": ["country/GTM"]},
        "requested_window": window if window is not None else {"kind": "range", "start_year": 2010},
        "slots": [{"property": "gender", "binding": {"state": "unbound"}}],
    }


def _described_stored_definition(**identity_kwargs: Any) -> StoredDefinition:
    canonical_bytes = canonicalize(_described_identity_doc(**identity_kwargs))
    return StoredDefinition(
        spec_id=spec_id_for(canonical_bytes), schema_version=1, canonical_bytes=canonical_bytes
    )


async def test_the_mint_posts_the_spec_id_and_its_definition_alone() -> None:
    stored = _described_stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id},
    )

    assert result.is_error is False
    assert requests[0]["input"] == {
        "kind": "spec_id",
        "spec_id": stored.spec_id,
        "scope": {},
        "definition": {
            "schema_version": 1,
            "spec_id": stored.spec_id,
            "identity": _described_identity_doc(),
        },
    }
    assert result.structured_content is not None
    assert result.structured_content["definition"]["spec_id"] == stored.spec_id


async def test_the_registry_fallback_mint_posts_the_spec_id_alone() -> None:
    spec_id = "spec_" + "a" * 32
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    result = await _call_get_data(
        handler,
        _StubStore(None),
        {"spec_id": spec_id},
    )

    assert result.is_error is False
    assert requests[0]["input"] == {"kind": "spec_id", "spec_id": spec_id, "scope": {}}


async def test_a_member_list_is_refused_before_any_call() -> None:
    """apis resolves a family's members itself and takes no list."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("a refused argument must not reach dfo-apis")

    result = await _call_get_data(
        handler,
        _StubStore(_described_stored_definition()),
        {
            "spec_id": "spec_" + "a" * 32,
            "resolved_stat_var_dcids": ["Count_Person"],
        },
    )

    assert result.is_error is True


async def test_a_scoped_remint_stores_the_new_identity_alone() -> None:
    stored = _described_stored_definition()
    window = {"kind": "range", "start_year": 2020, "end_year": 2020}
    windowed = _described_identity_doc(window=window)
    windowed_spec_id = spec_id_for(canonicalize(windowed))
    response = _manifest_response(spec_id=windowed_spec_id)
    response["definition"]["identity"] = windowed
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=response)

    store = _RecordingStore(stored)
    result = await _call_get_data(
        handler,
        store,
        {
            "spec_id": stored.spec_id,
            "scope": {"window": window},
        },
    )

    assert result.is_error is False
    assert len(requests) == 1
    assert store.put_calls == [
        StoredDefinition(
            spec_id=windowed_spec_id, schema_version=1, canonical_bytes=canonicalize(windowed)
        )
    ]


# End-to-end materialisation: a real `get_data` call, through the real
# `materialise_and_register`, registers a real frame in the shared store.


def _parquet_bytes() -> bytes:
    """A one-row frame in the canonical layout a version's canonical frame is in."""
    return _frame_parquet(["dcid:Test"])


def _serve_canonical_frames(
    monkeypatch: pytest.MonkeyPatch, bytes_by_cv: Mapping[str, bytes]
) -> None:
    """Answer the canonical-frame lookup of each `content_version` in `bytes_by_cv`
    as the snapshot route would list those bytes."""

    async def locate(ref: FrameRef, **_: Any) -> tuple[str, str]:
        data = bytes_by_cv[ref.content_version]
        return digest_of(data), f"https://apis.test/{ref.content_version}"

    monkeypatch.setattr("data_mcp.frames.register._locate_canonical_frame", locate)


async def test_successful_get_data_call_registers_a_frame_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real `materialise_and_register` (not the module's own autouse stub above)
    fetches, parses, and registers a frame for a real `get_data` call. The bare
    signed-URL GET is the one hop `get_data/tool.py` never threads a test transport
    into (see `data_mcp.frames.register.materialise_and_register`'s own `transport`
    parameter, which `frames/test_register.py` exercises directly); patched here
    at `fetch_artifact_bytes` so this test proves the tool-to-store wiring without
    opening a real socket.
    """
    monkeypatch.undo()  # remove this module's own autouse stub for this one test
    stored = _stored_definition()
    data = _parquet_bytes()
    content_version = content_version_of(data)
    rendering_digest = "sha256:" + "4" * 64
    fetched: list[tuple[str, str | None]] = []

    async def fake_fetch(*, artifact_digest: str, link: str | None, **_kwargs: Any) -> bytes:
        fetched.append((artifact_digest, link))
        return data

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fake_fetch)
    minted = _manifest_response(
        spec_id=stored.spec_id, content_version=content_version, artifact_digest=rendering_digest
    )
    # The snapshot of the version lists its canonical frame beside the rendering.
    snapshot = json.loads(json.dumps(minted))
    snapshot["artifacts"].append(
        snapshot["artifacts"][0]
        | {
            "artifact_digest": digest_of(data),
            "rendering": dict(CANONICAL_FRAME_RENDERING),
            "url": f"/api/datasets/{stored.spec_id}/{content_version}/files/canonical",
        }
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=minted)
        if request.url.path == f"/api/datasets/{stored.spec_id}/{content_version}":
            return httpx2.Response(200, json=snapshot)
        raise AssertionError(f"unexpected call to {request.url.path}")

    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)
    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    # Checked on `frame_store` directly, not via `get_frame_store()`: `Client(mcp)`'s own
    # shutdown lifespan already ran and cleared the process-wide holder by the time
    # `_call_get_data` returns (its `return` sits inside the `async with Client(mcp)`
    # block, so the block's exit -- and `aclose_frame_store()` with it -- happens before
    # control reaches here). `InMemoryMaterialisationStore.aclose()` is a no-op, so the
    # object itself still holds what was registered.
    stored_frame = await frame_store.get(
        FrameRef(spec_id=stored.spec_id, content_version=content_version)
    )
    assert stored_frame is not None
    frame, _trace = stored_frame
    assert len(frame.rows) == 1
    assert [(digest, link and link.rsplit("/", 1)[-1]) for digest, link in fetched] == [
        (digest_of(data), "canonical")
    ]


async def test_a_frame_request_reads_the_frame_artifact_past_a_long_layout_one_listed_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mint asks for `layout: "frame"`, and of a manifest listing the long-layout
    file under the same pair first, the frame file is the one the result names. The frame
    registered is the version's canonical frame."""
    monkeypatch.undo()  # remove this module's own autouse stub for this one test
    stored = _stored_definition()
    data = _parquet_bytes()
    content_version = content_version_of(data)
    frame_digest = "sha256:" + "5" * 64
    _serve_canonical_frames(monkeypatch, {content_version: data})
    manifest = _manifest_response(
        spec_id=stored.spec_id, content_version=content_version, artifact_digest=frame_digest
    )
    long_layout = {
        **manifest["artifacts"][0],
        "artifact_digest": "sha256:" + "9" * 64,
        "rendering": {"bundle": False, "format": "parquet", "layout": 2},
    }
    manifest["artifacts"].insert(0, long_layout)
    posted: list[dict[str, Any]] = []
    fetched_digests: list[str] = []

    async def fake_fetch(*, artifact_digest: str, **_kwargs: Any) -> bytes:
        fetched_digests.append(artifact_digest)
        return data

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fake_fetch)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posted.append(json.loads(request.content))
            return httpx2.Response(200, json=manifest)
        raise AssertionError(f"unexpected call to {request.url.path}")

    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)
    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert [body["options"] for body in posted] == [
        {"format": "parquet", "bundle": False, "layout": "frame"}
    ]
    assert fetched_digests == [digest_of(data)]
    assert result.structured_content is not None
    assert [a["artifact_digest"] for a in result.structured_content["artifacts"]] == [frame_digest]
    assert (
        await frame_store.get(FrameRef(spec_id=stored.spec_id, content_version=content_version))
        is not None
    )


# Per-series statistics: fetched, rendered, and degraded


async def test_statistics_are_fetched_and_rendered_in_the_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    async def fake_fetch(**_kwargs: Any) -> list[SeriesStatisticsModel]:
        return [
            SeriesStatisticsModel.model_validate(
                {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "entities": [{"role": "recipient", "ref": "country/KEN"}],
                    "facet": {"unit": "USD"},
                    "observations": 1,
                    "first": {"value": 1000.0, "period": "2015"},
                    "latest": {"value": 1000.0, "period": "2015"},
                    "minimum": {"value": 1000.0, "period": "2015"},
                    "maximum": {"value": 1000.0, "period": "2015"},
                }
            )
        ]

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fake_fetch)
    country = load_node_fixture("node_country")
    mint = _manifest_response_with_statistics(spec_id=stored.spec_id)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=mint)
        if request.url.path == NODES_PATH:
            assert json.loads(request.content)["dcids"] == [country["ref"]]
            return httpx2.Response(200, json={"nodes": [country]})
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id}, routes_nodes=True
    )

    assert result.is_error is False
    # The place bound in the identity is named by its label, and one series reads as
    # its figure and period.
    assert text_of(result).split("\n\n")[:2] == [
        "The data on flows to Kenya, 2015, in US dollars.",
        "US$1,000 (2015)",
    ]
    # The series line, after the lead and the blank line, is the list a reader may drop.
    assert (result.meta or {})[DIGEST_LIST_LINES_META_KEY] == [[2, 3]]


@pytest.mark.parametrize("statistics_spent_their_share", [False, True])
async def test_a_breakdown_code_cell_is_named_by_its_label_and_a_label_cell_stays(
    monkeypatch: pytest.MonkeyPatch, statistics_spent_their_share: bool
) -> None:
    """A dcid cell reads as its label with the dcid after it, and a label cell as it
    is. A statistics read that ran to its own deadline leaves the label read the
    time the digest keeps beyond it."""
    stored = _stored_definition()
    cells = ("CRSPurposeCode15220", "agriculture")
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)

    async def fake_fetch(*, deadline: CallDeadline, **_kwargs: Any) -> list[SeriesStatisticsModel]:
        if statistics_spent_their_share:
            clock.now = deadline.expires_at
        point = {"value": 1000.0, "period": "2015"}
        return [
            SeriesStatisticsModel.model_validate(
                {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "entities": [
                        {"role": "recipient", "ref": "country/KEN"},
                        {"role": "stat_var_crsPurpose", "ref": cell},
                    ],
                    "facet": {"unit": "USD"},
                    "observations": 1,
                    **dict.fromkeys(("first", "latest", "minimum", "maximum"), point),
                }
            )
            for cell in cells
        ]

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fake_fetch)
    held = {node["ref"]: node for node in map(load_node_fixture, ("node_code", "node_country"))}
    node_requests: list[list[str]] = []
    mint = _manifest_response_with_statistics(spec_id=stored.spec_id, series_count=len(cells))

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=mint)
        if request.url.path == NODES_PATH:
            dcids = json.loads(request.content)["dcids"]
            node_requests.append(dcids)
            entries = [held.get(dcid, {"ref": dcid, "status": "not_held"}) for dcid in dcids]
            return httpx2.Response(200, json={"nodes": entries})
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id}, routes_nodes=True
    )

    assert result.is_error is False
    text = text_of(result)
    assert text.split("\n\n")[1].splitlines() == [
        "civilian peace-building, conflict prevention and resolution (CRSPurposeCode15220):"
        " US$1,000 (2015)",
        "agriculture: US$1,000 (2015)",
    ]
    # The identity's place is read once, with the digest's other refs; the codes in a
    # batch of their own.
    assert sorted(node_requests) == [list(cells), ["country/KEN"]]


class _DumpFails:
    """A node whose dump raises, standing for a fault in get_data's own code."""

    def model_dump(self, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("a bug outside parsing")


async def _invalid_answer(_dcids: Any) -> Any:
    raise ValueError("the nodes route answered 'x' for a request for 'country/KEN'")


async def _dump_fails(_dcids: Any) -> Any:
    return {"country/KEN": _DumpFails()}


@pytest.mark.parametrize(
    ("describe", "levels"),
    [
        pytest.param(_invalid_answer, [logging.WARNING], id="invalid answer"),
        pytest.param(_dump_fails, [logging.ERROR, logging.WARNING], id="bug outside parsing"),
    ],
)
async def test_a_label_read_fault_is_a_warning_only_when_the_answer_was_invalid(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    describe: Any,
    levels: list[int],
) -> None:
    """An answer the nodes route got wrong reads as an upstream failure, one warning. A
    `ValueError` from get_data's own code is a bug, logged as an error with its traceback.
    Either way the cell keeps its value."""
    monkeypatch.setattr(get_data_mint.node_lookup, "describe_nodes", describe)
    point = {"value": 1000.0, "period": "2015"}
    series = SeriesStatisticsModel.model_validate(
        {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "entities": [{"role": "recipient", "ref": "country/KEN"}],
            "facet": {"unit": "USD"},
            "observations": 1,
            **dict.fromkeys(("first", "latest", "minimum", "maximum"), point),
        }
    )

    with caplog.at_level(logging.WARNING, logger="common.reading.breakdown_labels"):
        labels = await get_data_mint._fetch_cell_labels([series], deadline=CallDeadline.after(10.0))

    assert labels.labels == {}
    assert [record.levelno for record in caplog.records] == levels


async def test_a_statistics_fetch_failure_says_the_figures_could_not_be_fetched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    async def failing_fetch(**_kwargs: Any) -> list[SeriesStatisticsModel]:
        raise SeriesStatisticsSchemaError("expected dfo.schema=... got None")

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", failing_fetch)

    handler = _mint_only_handler(200, _manifest_response_with_statistics(spec_id=stored.spec_id))
    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert STATISTICS_UNFETCHED in text_of(result).split("\n\n")
    assert (result.meta or {})[DIGEST_LIST_LINES_META_KEY] == []


async def test_statistics_past_the_cap_never_fetches(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = _stored_definition()
    calls: list[object] = []

    async def fake_fetch(**kwargs: Any) -> list[SeriesStatisticsModel]:
        calls.append(kwargs)
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fake_fetch)

    response = _manifest_response_with_statistics(spec_id=stored.spec_id, series_count=9)
    response["trace"] = {
        "resolved_stat_vars": [
            {"ref": f"dcid:Var{index}", "observation_count": 1} for index in range(9)
        ]
    }
    handler = _mint_only_handler(200, response)
    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert calls == []
    # Over the cap, the digest says what the data is split by and names no series.
    assert "The data is split by 9 measures." in text_of(result).split("\n\n")
    assert "MalariaGrantDisbursements" not in text_of(result)


# The call deadline: every step takes its bound from what remains of one deadline


def _resolved_uganda() -> httpx2.Response:
    return httpx2.Response(
        200,
        json={"results": [resolved_result("Uganda", "country/UGA")]},
    )


async def test_a_direct_call_takes_its_deadline_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override between the 165s default and the 170s cap takes effect."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    settings.set(Settings(get_data_deadline_s=168.0))
    stored = _stored_definition()
    expires_at: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    async def materialise(
        *, manifest: Manifest, deadline: CallDeadline, **_: Any
    ) -> MaterialisationOutcome:
        expires_at.append(deadline.expires_at)
        return MaterialisationOutcome(
            status="registered", attempts=1, frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert expires_at == [168.0]


async def test_entity_resolution_past_its_share_of_the_deadline_refuses_before_minting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 50.05s deadline leaves pre-mint work 0.05s before the 50s it must keep."""
    settings.set(Settings(get_data_deadline_s=50.05))
    stored = _stored_definition()
    paths: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        await asyncio.sleep(1.0)
        return _resolved_uganda()

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["service"] == "dfo-apis"
    assert paths == ["/api/graph/resolve"]


async def test_the_mint_post_gets_its_own_cap_whatever_the_call_has_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolution spends 20s of the 165s deadline. The call waits on its POST only
    165 - 20 - 30 = 115s, but the POST gets its whole 125s cap, so a call that joins
    it with more time left can still take apis' answer."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    mint_read_timeouts: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/graph/resolve":
            clock.now += 20.0
            return _resolved_uganda()
        if request.url.path == "/api/datasets":
            mint_read_timeouts.append(request.extensions["timeout"]["read"])
            return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "scope": {"entities": {"recipient": ["Uganda"]}}},
    )

    assert result.is_error is False
    assert mint_read_timeouts == [pytest.approx(DIRECT_CALL_BUDGET.mint_timeout_s)]


async def test_a_mint_post_cut_by_the_deadline_refuses_as_unanswered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        clock.now += 140.0
        await _body_written(request)
        raise httpx2.ReadTimeout("no answer", request=request)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["spec_id"] == stored.spec_id
    assert result.structured_content["fix"]["elapsed_s"] == 140.0
    assert "may still be running it" in result.structured_content["message"]
    assert "is safe" in result.structured_content["message"]


async def test_a_mint_post_cut_by_its_own_cap_with_deadline_left_refuses_as_unanswered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mint POST's own `CallBudget.mint_timeout_s` (125s) cap ends it first, well inside the
    165s call deadline (135s remained after the pre-mint reserve). apis does not
    cancel a mint whose client went away, so this refuses with `mint_unanswered`, like
    a deadline-cut POST, whose message says the mint may still be running."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        clock.now += 125.0
        await _body_written(request)
        raise httpx2.ReadTimeout("no answer", request=request)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["fix"]["spec_id"] == stored.spec_id
    assert "may still be running it" in result.structured_content["message"]


async def test_a_near_deadline_async_mint_finishes_inside_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 202 after 100s, then 20s of polling to `done`, leaves 45s: the frame fetch
    and the statistics fetch each see what is left, and the call returns its digest
    with the deadline unspent."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    seen_remaining: dict[str, float] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            clock.now += 100.0
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "pending",
                        "retry_after_ms": 1,
                    }
                },
            )
        if request.url.path == _OPERATION_POLL_PATH:
            clock.now += 20.0
            return httpx2.Response(
                200,
                json={
                    "operation": {"operation_id": _OPERATION_ID, "status": "done"},
                    "manifest": _manifest_response_with_statistics(spec_id=stored.spec_id),
                },
            )
        raise AssertionError(f"unexpected call to {request.url.path}")

    async def materialise(
        *, manifest: Manifest, deadline: CallDeadline, **_: Any
    ) -> MaterialisationOutcome:
        seen_remaining["frame"] = deadline.remaining()
        return MaterialisationOutcome(
            status="registered", attempts=1, frame_ref=mint_pair(manifest)
        )

    async def fetch_statistics(*, deadline: CallDeadline, **_: Any) -> list[SeriesStatisticsModel]:
        seen_remaining["statistics"] = deadline.remaining()
        return []

    monkeypatch.setattr(get_data_mint, "materialise_and_register", materialise)
    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert seen_remaining == {"frame": 45.0, "statistics": 42.0}
    assert clock.now < 165.0


# The external call budget


def _poll_waits_move(clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the operation poll's waits move `clock` instead of real time."""

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(
        get_data_mint,
        "resolve_operation_response",
        functools.partial(get_data_mint.resolve_operation_response, sleep=sleep),
    )


def _operation_done_at(clock: FakeClock, *, done_at: float, spec_id: str) -> Handler:
    """apis for one mint over its sync budget, done once `clock` reaches `done_at`.

    Every POST answers 202 with the same operation id, as a repeat submit rejoins
    the operation while coverage is unchanged.
    """

    def status() -> str:
        return "done" if clock.now >= done_at else "running"

    def handler(request: httpx2.Request) -> httpx2.Response:
        operation = {"operation_id": _OPERATION_ID, "status": status()}
        if request.url.path == "/api/datasets":
            return httpx2.Response(202, json={"operation": operation})
        if request.url.path == _OPERATION_POLL_PATH:
            body: dict[str, Any] = {"operation": operation}
            if operation["status"] == "done":
                body["manifest"] = _manifest_response(spec_id=spec_id)
            return httpx2.Response(200, json=body)
        raise AssertionError(f"unexpected call to {request.url.path}")

    return handler


async def test_an_external_call_refuses_a_202_inside_42s_and_a_repeat_returns_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The poll stops with the external budget's 10s post-mint reserve in hand, and
    the repeat call the refusal asks for rejoins the operation and returns its frame."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    _poll_waits_move(clock, monkeypatch)
    stored = _stored_definition()
    handler = _operation_done_at(clock, done_at=50.0, spec_id=stored.spec_id)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        first = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})
        first_ended_at = clock.now
        assert first.structured_content is not None
        clock.now += first.structured_content["retry_after_s"]
        second_started_at = clock.now
        second = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert first.is_error is True
    assert first.structured_content["code"] == "operation_still_processing"
    assert first.structured_content["retry_after_s"] == 5.0
    assert EXTERNAL_CALL_BUDGET.deadline_s is not None
    assert (
        first_ended_at <= EXTERNAL_CALL_BUDGET.deadline_s - EXTERNAL_CALL_BUDGET.post_mint_reserve_s
    )
    assert second.is_error is False
    assert _frame_ref(second)["spec_id"] == stored.spec_id
    assert clock.now - second_started_at < 45.0


async def test_an_external_call_sees_a_125s_operation_finish_within_four_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    _poll_waits_move(clock, monkeypatch)
    stored = _stored_definition()
    handler = _operation_done_at(clock, done_at=125.0, spec_id=stored.spec_id)
    outcomes: list[str] = []
    durations: list[float] = []

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        for _ in range(4):
            started_at = clock.now
            result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})
            durations.append(clock.now - started_at)
            if not result.is_error:
                outcomes.append("frame")
                break
            assert result.structured_content is not None
            outcomes.append(result.structured_content["code"])
            clock.now += result.structured_content["retry_after_s"]

    assert outcomes == ["operation_still_processing"] * 3 + ["frame"]
    assert all(duration < 45.0 for duration in durations)


async def test_an_external_mint_post_gets_the_32s_before_the_reserve_and_promises_no_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A synchronous mint slower than the external budget allows gets no answer; the
    refusal says a repeat may run it again rather than that a repeat is safe."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    mint_read_timeouts: list[float] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        mint_read_timeouts.append(request.extensions["timeout"]["read"])
        await _body_written(request)
        clock.now += 32.0
        raise httpx2.ReadTimeout("no answer", request=request)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert mint_read_timeouts == [pytest.approx(32.0, abs=0.01)]
    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert result.structured_content["retry_mode"] == "retry_after_delay"
    assert result.structured_content["retry_after_s"] == pytest.approx(93.0)
    message = result.structured_content["message"]
    assert "may still be running it upstream" in message
    assert "runs the request again from the start" in message
    assert "is safe" not in message


def _mint_never_answers(clock: FakeClock, posted: list[str]) -> Handler:
    """apis running every mint synchronously for longer than the external
    budget's 32s: each POST records its spec_id and gets no answer."""

    async def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        posted.append(json.loads(request.content)["input"]["spec_id"])
        await _body_written(request)
        clock.now += 35.0
        raise httpx2.ReadTimeout("no answer", request=request)

    return handler


_SPARE_SLOT_KEY = "spare-slot-"


@pytest.fixture(params=[1, 2], ids=["one_slot", "two_slots"])
def mint_slots(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Outside mint slots per process. With two, one slot is held for good by a mint
    that no answer or window end will free, so a test sees the one slot the first
    call to use it competes for, and the ledger counts both."""
    slots: int = request.param
    monkeypatch.setenv("EXTERNAL_MINT_CONCURRENCY", str(slots))
    get_data_mint._mint_ledger._held.extend(
        HeldMint(
            request_key=f"{_SPARE_SLOT_KEY}{index}",
            started_at=0.0,
            answer_by=0.0,
            expires_at=1e12,
            post_ended=True,
        )
        for index in range(slots - 1)
    )
    return slots


def _real_holds() -> list[HeldMint]:
    """The ledger's holds, less the `mint_slots` fixture's spare slots."""
    return [
        mint
        for mint in get_data_mint._mint_ledger._held
        if not mint.request_key.startswith(_SPARE_SLOT_KEY)
    ]


async def test_an_abandoned_external_mint_holds_its_slot_until_its_window_ends(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """apis runs an abandoned synchronous mint for up to 120s after its POST, and the
    ledger holds its slot a further margin past that. Until then a mint for another
    definition finds the one external slot held and refuses without sending, with the
    time left as its wait."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    # The clock moves only when the test moves it, so a slot wait would run out on
    # real time; this test is about the window alone.
    monkeypatch.setattr(get_data_mint, "_MINT_SLOT_WAIT_S", 0.0)
    first, second = _stored_definition(), _stored_definition(shape_id="OtherShape")
    posted: list[str] = []
    handler = _mint_never_answers(clock, posted)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        abandoned = await _call_get_data(handler, _StubStore(first), {"spec_id": first.spec_id})
        clock.now = 124.5
        refused = await _call_get_data(handler, _StubStore(second), {"spec_id": second.spec_id})
        clock.now = 125.0
        admitted = await _call_get_data(handler, _StubStore(second), {"spec_id": second.spec_id})

    assert abandoned.structured_content is not None
    assert abandoned.structured_content["retry_after_s"] == pytest.approx(90.0)
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["fix"] == {
        "service": "dfo-apis",
        "limit": mint_slots,
        "post_open": False,
    }
    assert refused.structured_content["retry_after_s"] == pytest.approx(0.5)
    assert admitted.structured_content is not None
    assert admitted.structured_content["fix"]["spec_id"] == second.spec_id
    assert posted == [first.spec_id, second.spec_id]


async def test_a_repeat_of_an_abandoned_external_mint_refuses_until_its_window_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repeat of the same call inside the window would start the same mint twice; it
    refuses with the time left, and a repeat once that has passed mints again."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    posted: list[str] = []
    handler = _mint_never_answers(clock, posted)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})
        clock.now = 40.0
        refused = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})
        assert refused.structured_content is not None
        clock.now += refused.structured_content["retry_after_s"]
        await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_after_s"] == pytest.approx(85.0)
    assert refused.structured_content["fix"] == {
        "service": "dfo-apis",
        "spec_id": stored.spec_id,
        "started_s_ago": 40.0,
    }
    assert posted == [stored.spec_id, stored.spec_id]


async def test_a_direct_call_is_neither_limited_nor_counted_by_the_mint_ledger(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """With the external slot held, direct calls still mint, and a direct mint that got
    no answer holds no slot: an external call for its definition mints once the
    external mint's window has ended."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    held, other = _stored_definition(), _stored_definition(shape_id="OtherShape")
    posted: list[str] = []
    answers = iter(["none", "manifest", "none", "manifest"])

    async def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if next(answers) == "none":
            await _body_written(request)
            clock.now += 35.0
            raise httpx2.ReadTimeout("no answer", request=request)
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        await _call_get_data(handler, _StubStore(held), {"spec_id": held.spec_id})
    served = await _call_get_data(handler, _StubStore(other), {"spec_id": other.spec_id})
    unanswered = await _call_get_data(handler, _StubStore(other), {"spec_id": other.spec_id})
    clock.now = 125.0
    with use_call_budget(EXTERNAL_CALL_BUDGET):
        external = await _call_get_data(handler, _StubStore(other), {"spec_id": other.spec_id})

    assert served.is_error is False
    assert unanswered.structured_content is not None
    assert unanswered.structured_content["retry_after_s"] == 5.0
    assert external.is_error is False
    assert posted == [held.spec_id, other.spec_id, other.spec_id, other.spec_id]


class _StoreById(_StubStore):
    """A store that answers each held definition by its own spec_id."""

    def __init__(self, *stored: StoredDefinition) -> None:
        super().__init__(None)
        self._by_id = {definition.spec_id: definition for definition in stored}

    @override
    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        self.get_calls.append((spec_id, schema_version))
        return self._by_id.get(spec_id)


async def test_an_external_mint_waits_for_a_slot_a_running_post_frees(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """With the one slot held by a POST still open, a second call waits for it and
    mints once apis answers the first."""
    first, second = _stored_definition(), _stored_definition(shape_id="OtherShape")
    first_posted, release = asyncio.Event(), asyncio.Event()
    posted: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == first.spec_id:
            first_posted.set()
            await release.wait()
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            client_holder.set_client(upstream)
            async with Client(mcp) as client:
                set_store(_StoreById(first, second))
                first_call = asyncio.create_task(
                    client.call_tool("get_data", {"spec_id": first.spec_id}, raise_on_error=False)
                )
                await first_posted.wait()
                second_call = asyncio.create_task(
                    client.call_tool("get_data", {"spec_id": second.spec_id}, raise_on_error=False)
                )
                await asyncio.sleep(0.2)
                waited = not second_call.done()
                release.set()
                results = await asyncio.gather(first_call, second_call)

    assert waited
    assert [result.is_error for result in results] == [False, False]
    assert posted == [first.spec_id, second.spec_id]


async def _call_on(client: Client, spec_id: str) -> CallToolResult:
    return await client.call_tool("get_data", {"spec_id": spec_id}, raise_on_error=False)


async def test_a_call_waiting_for_a_slot_opens_no_post_for_others_to_join(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """A direct call for the request an outside call waits to mint posts its own, since
    the waiting call has sent nothing it could join."""
    holder, wanted = _stored_definition(), _stored_definition(shape_id="OtherShape")
    holder_posted, release = asyncio.Event(), asyncio.Event()
    posted: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == holder.spec_id:
            holder_posted.set()
            await release.wait()
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as direct:
            direct_context = contextvars.copy_context()
            with use_call_budget(EXTERNAL_CALL_BUDGET):
                async with Client(mcp) as outside:
                    set_store(_StoreById(holder, wanted))
                    holding = asyncio.create_task(_call_on(outside, holder.spec_id))
                    await holder_posted.wait()
                    waiting = asyncio.create_task(_call_on(outside, wanted.spec_id))
                    await asyncio.sleep(0.1)
                    async with asyncio.timeout(2.0):
                        served = await asyncio.create_task(
                            _call_on(direct, wanted.spec_id), context=direct_context
                        )
                    release.set()
                    results = await asyncio.gather(holding, waiting)

    assert served.is_error is False
    assert [result.is_error for result in results] == [False, False]
    assert posted[:2] == [holder.spec_id, wanted.spec_id]


async def test_a_post_sent_that_breaks_unanswered_keeps_its_slot_and_ends_the_wait(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """A POST whose body went out and whose connection then broke may have started the
    mint, so its slot stays held for the window, and the call waiting for that slot
    refuses at once."""
    holder, wanted = _stored_definition(), _stored_definition(shape_id="OtherShape")
    holder_posted, fail = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        if spec_id == holder.spec_id:
            await _body_written(request)
            holder_posted.set()
            await fail.wait()
            raise httpx2.ReadError("reset", request=request)
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            client_holder.set_client(upstream)
            async with Client(mcp) as client:
                set_store(_StoreById(holder, wanted))
                holding = asyncio.create_task(_call_on(client, holder.spec_id))
                await holder_posted.wait()
                waiting = asyncio.create_task(_call_on(client, wanted.spec_id))
                await asyncio.sleep(0.1)
                fail.set()
                async with asyncio.timeout(2.0):
                    refused = await waiting
                unanswered = await holding

    assert unanswered.structured_content is not None
    assert unanswered.structured_content["fix"]["spec_id"] == holder.spec_id
    assert unanswered.structured_content["retry_after_s"] > 60.0
    assert refused.structured_content is not None
    assert refused.structured_content["fix"] == {
        "service": "dfo-apis",
        "limit": mint_slots,
        "post_open": False,
    }
    assert refused.structured_content["retry_after_s"] > 60.0


async def test_a_post_refused_before_it_was_sent_frees_its_slot_and_retries_soon(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """A connection refused before the body went out reached nothing in apis: the call
    refuses with the short wait, and the next outside mint takes the one slot at once."""
    failed, other = _stored_definition(), _stored_definition(shape_id="OtherShape")
    posted: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == failed.spec_id:
            raise httpx2.ConnectError("refused", request=request)
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        refused = await _call_get_data(handler, _StubStore(failed), {"spec_id": failed.spec_id})
        admitted = await _call_get_data(handler, _StubStore(other), {"spec_id": other.spec_id})

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_after_s"] == DEADLINE_RETRY_AFTER_S
    assert refused.structured_content["fix"] == {"service": "dfo-apis", "spec_id": failed.spec_id}
    assert admitted.is_error is False
    assert posted == [failed.spec_id, other.spec_id]


@pytest.mark.parametrize(
    ("stages", "sent"),
    [((), False), (("started",), True), (("started", "complete"), True)],
    ids=["before_send", "write_started", "after_send"],
)
async def test_a_mint_post_cancelled_frees_its_slot_only_when_nothing_was_sent(
    mint_slots: int, stages: tuple[str, ...], sent: bool
) -> None:
    """A call cancelled while its POST waits frees the slot when the body's write never
    began, and keeps it, marked ended, once apis may have started the mint, which it
    may have from the moment the write began, before it reports complete."""
    entered, never = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_write_events(request, *stages)
        entered.set()
        await never.wait()
        raise AssertionError("the POST is cancelled first")

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            posting = asyncio.create_task(
                get_data_mint._post_mint(
                    upstream,
                    {"input": {"kind": "spec_id", "spec_id": "spec_" + "a" * 32}},
                    spec_id="spec_" + "a" * 32,
                    settings=Settings(),
                    deadline=CallDeadline.after(EXTERNAL_CALL_BUDGET.deadline_s or 42.0),
                )
            )
            await entered.wait()
            posting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await posting

    held = _real_holds()
    assert [mint.post_ended for mint in held] == ([True] if sent else [])


@pytest.mark.parametrize(
    ("stages", "failure", "sent"),
    [
        ((), httpx2.ConnectError, False),
        (("started",), httpx2.WriteTimeout, True),
    ],
    ids=["connect_failed", "write_timed_out"],
)
async def test_a_mint_post_that_fails_frees_its_slot_only_when_its_write_never_began(
    mint_slots: int, stages: tuple[str, ...], failure: type[httpx2.TransportError], sent: bool
) -> None:
    """A connection that fails before the body's write begins reached nothing in apis,
    so the slot frees and the call refuses `mint_not_sent` with the short wait. A write
    that times out once begun may have handed apis the whole body, so the slot stays
    held for the window and the call refuses `mint_unanswered` with what is left of it."""
    spec_id = "spec_" + "a" * 32

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_write_events(request, *stages)
        raise failure("failed", request=request)

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            refused = await get_data_mint._post_mint(
                upstream,
                {"input": {"kind": "spec_id", "spec_id": spec_id}},
                spec_id=spec_id,
                settings=Settings(),
                deadline=CallDeadline.after(EXTERNAL_CALL_BUDGET.deadline_s or 42.0),
            )

    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert [mint.post_ended for mint in _real_holds()] == ([True] if sent else [])
    if sent:
        assert refusal["retry_after_s"] > 60.0
        assert set(refusal["fix"]) == {"service", "spec_id", "elapsed_s"}
    else:
        assert refusal["retry_after_s"] == DEADLINE_RETRY_AFTER_S
        assert refusal["fix"] == {"service": "dfo-apis", "spec_id": spec_id}


async def test_a_call_waiting_for_a_slot_joins_a_post_of_its_request_that_opens_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """An outside call waits for a slot behind a held mint while a direct call, which
    takes no slot, opens a POST of the same request. The waiting call joins it at once
    and takes its answer, well inside its wait, and apis gets one POST of the request."""
    holder_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "a" * 32}}
    wanted_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "b" * 32}}
    holder_posted, wanted_posted = asyncio.Event(), asyncio.Event()
    release_holder, answer_wanted = asyncio.Event(), asyncio.Event()
    posted: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await _body_written(request)
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == holder_body["input"]["spec_id"]:
            holder_posted.set()
            await release_holder.wait()
        else:
            wanted_posted.set()
            await answer_wanted.wait()
        return httpx2.Response(200, json={})

    def post(upstream: UpstreamClient, body: dict[str, Any]) -> asyncio.Task[Any]:
        return asyncio.create_task(
            get_data_mint._post_mint(
                upstream,
                body,
                spec_id=body["input"]["spec_id"],
                settings=Settings(),
                deadline=CallDeadline.after(120.0),
            )
        )

    async with _client(answering_nodes(handler)) as upstream:
        async with asyncio.timeout(4.0):
            with use_call_budget(EXTERNAL_CALL_BUDGET):
                holding = post(upstream, holder_body)
                await holder_posted.wait()
                waiting = post(upstream, wanted_body)
                await asyncio.sleep(0.05)
            direct = post(upstream, wanted_body)
            await wanted_posted.wait()
            await asyncio.sleep(0.05)
            answer_wanted.set()
            joined = await asyncio.wait_for(waiting, timeout=1.0)
            release_holder.set()
            results = await asyncio.gather(holding, direct)

    assert isinstance(joined, httpx2.Response)
    assert all(isinstance(result, httpx2.Response) for result in results)
    assert posted == [holder_body["input"]["spec_id"], wanted_body["input"]["spec_id"]]
    assert _real_holds() == []


async def test_a_call_that_joined_a_post_never_sent_waits_only_what_is_left_of_its_slot_wait(
    mint_slots: int,
) -> None:
    """An outside call waits for a slot behind an open POST, joins a direct POST of its
    request that opens meanwhile, and that POST fails 4.8 s in on the call's clock
    before its body's write began. The call waits for a slot again only for the 0.2 s
    left of its one 5 s wait, and refuses once that has run out."""
    clock = FakeClock()
    wanted_body = {"input": {"kind": "spec_id", "spec_id": "spec_" + "b" * 32}}
    get_data_mint._mint_ledger._held.append(
        HeldMint(request_key="holder", started_at=0.0, answer_by=1e12, expires_at=1e12)
    )

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.05)
        clock.now += 4.8
        raise httpx2.ConnectError("refused", request=request)

    async with _client(answering_nodes(handler)) as upstream:
        with use_call_budget(EXTERNAL_CALL_BUDGET):
            waiting = asyncio.create_task(
                get_data_mint._post_mint(
                    upstream,
                    wanted_body,
                    spec_id=wanted_body["input"]["spec_id"],
                    settings=Settings(),
                    deadline=CallDeadline(
                        expires_at=EXTERNAL_CALL_BUDGET.deadline_s or 42.0, clock=clock
                    ),
                )
            )
        await asyncio.sleep(0.05)
        direct = await get_data_mint._post_mint(
            upstream,
            wanted_body,
            spec_id=wanted_body["input"]["spec_id"],
            settings=Settings(),
            deadline=CallDeadline.after(_DIRECT_DEADLINE_S),
        )
        started = asyncio.get_running_loop().time()
        async with asyncio.timeout(2.0):
            refused = await waiting
        waited_again_s = asyncio.get_running_loop().time() - started

    assert isinstance(direct, ToolResult)
    assert (direct.structured_content or {})["fix"]["spec_id"] == wanted_body["input"]["spec_id"]
    assert isinstance(refused, ToolResult)
    refusal = refused.structured_content or {}
    assert refusal["code"] == "service_unavailable"
    assert refusal["fix"]["post_open"] is True
    assert 0.15 <= waited_again_s < 1.0


async def test_a_slot_won_too_late_to_mint_is_given_back(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """A call admitted with less than the shortest mint left refuses without sending,
    and frees the slot it was given."""
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    holder, wanted = _stored_definition(), _stored_definition(shape_id="OtherShape")
    holder_posted, release = asyncio.Event(), asyncio.Event()
    posted: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        if spec_id == holder.spec_id:
            holder_posted.set()
            await release.wait()
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        async with _client(answering_nodes(handler)) as upstream:
            client_holder.set_client(upstream)
            async with Client(mcp) as client:
                set_store(_StoreById(holder, wanted))
                holding = asyncio.create_task(_call_on(client, holder.spec_id))
                await holder_posted.wait()
                waiting = asyncio.create_task(_call_on(client, wanted.spec_id))
                await asyncio.sleep(0.1)
                clock.now += 20.0
                release.set()
                async with asyncio.timeout(2.0):
                    refused = await waiting
                await holding

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_after_s"] == DEADLINE_RETRY_AFTER_S
    assert refused.structured_content["fix"]["service"] == "dfo-apis"
    assert set(refused.structured_content["fix"]) == {"service", "detail"}
    assert posted == [holder.spec_id]
    assert _real_holds() == []


async def test_a_mint_with_no_id_token_refuses_unavailable_and_frees_its_slot(
    monkeypatch: pytest.MonkeyPatch,
    mint_slots: int,
) -> None:
    """A token that cannot be minted means the POST was never sent, so the external
    slot is freed at once and the next external mint is admitted."""
    failed, other = _stored_definition(), _stored_definition(shape_id="OtherShape")
    posted: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        spec_id = json.loads(request.content)["input"]["spec_id"]
        posted.append(spec_id)
        return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))

    with use_call_budget(EXTERNAL_CALL_BUDGET):
        refused = await _call_get_data(
            handler, _StubStore(failed), {"spec_id": failed.spec_id}, auth=id_token_auth(mints=0)
        )
        admitted = await _call_get_data(handler, _StubStore(other), {"spec_id": other.spec_id})

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_after_s"] == 5.0
    assert admitted.is_error is False
    assert posted == [other.spec_id]


def _statistics_manifest() -> Manifest:
    return strip_manifest(_manifest_response_with_statistics(spec_id="spec_" + "a" * 32))


async def test_statistics_below_the_floor_are_skipped_and_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    async def fetch_statistics(**kwargs: Any) -> list[SeriesStatisticsModel]:
        calls.append(kwargs)
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    clock = FakeClock()

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(7.9, clock=clock)
    )

    assert result == (None, True)
    assert calls == []


async def test_statistics_run_with_the_reserve_held_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_remaining: list[float] = []

    async def fetch_statistics(*, deadline: CallDeadline, **_: Any) -> list[SeriesStatisticsModel]:
        seen_remaining.append(deadline.remaining())
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    clock = FakeClock()

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(8.0, clock=clock)
    )

    assert result == ([], False)
    assert seen_remaining == [5.0]


async def test_a_statistics_fetch_that_outruns_its_deadline_degrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fetch_statistics(**_: Any) -> list[SeriesStatisticsModel]:
        raise TimeoutError

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(60.0)
    )

    assert result == (None, True)


@pytest.mark.parametrize(
    ("continuations", "continuing"),
    [
        pytest.param([], None, id="nothing-continued"),
        pytest.param(
            [{"axis": "measurementMethod", "method": "Estimated", "periods": ["2025", "2026"]}],
            "Estimated",
            id="continued",
        ),
    ],
)
async def test_statistics_fetch_passes_the_manifests_series_count_and_continuation(
    monkeypatch: pytest.MonkeyPatch, continuations: list[dict[str, Any]], continuing: str | None
) -> None:
    seen: list[tuple[int, str | None]] = []

    async def fetch_statistics(
        *, expected_series: int, continuing: str | None, **_: Any
    ) -> list[SeriesStatisticsModel]:
        seen.append((expected_series, continuing))
        return []

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)
    manifest = _statistics_manifest()
    manifest = manifest.model_copy(
        update={"trace": {**manifest.trace, "continuations": continuations}}
    )

    result = await get_data_mint._fetch_statistics_for_digest(
        manifest, deadline=CallDeadline.after(60.0)
    )

    assert result == ([], False)
    assert seen == [(manifest.series_count, continuing)]


async def test_a_row_count_mismatch_degrades_the_statistics_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fetch_statistics(**_: Any) -> list[SeriesStatisticsModel]:
        raise SeriesStatisticsSchemaError("decoded 0 row(s), but the manifest named 1")

    monkeypatch.setattr(get_data_mint, "fetch_series_statistics", fetch_statistics)

    result = await get_data_mint._fetch_statistics_for_digest(
        _statistics_manifest(), deadline=CallDeadline.after(60.0)
    )

    assert result == (None, True)


# Summed retrieval: `stat_vars="sum"` forwards a groupby, and the summed frame keys apart


async def test_a_summed_call_forwards_the_groupby_in_the_mint_body() -> None:
    stored = _stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200, json=_summed_manifest_response(spec_id=stored.spec_id, content_version="cv_2")
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "stat_vars": "sum"}
    )

    assert result.is_error is False
    assert requests == [
        {
            "schema_version": 1,
            "input": {
                "kind": "spec_id",
                "spec_id": stored.spec_id,
                "definition": {
                    "schema_version": 1,
                    "spec_id": stored.spec_id,
                    "identity": json.loads(stored.canonical_bytes),
                },
                "scope": {},
            },
            "options": {
                "format": "parquet",
                "bundle": False,
                "layout": "frame",
                "groupby": _SUM_GROUPBY,
            },
        }
    ]


async def test_a_separate_call_sends_no_groupby() -> None:
    stored = _stored_definition()
    options: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "stat_vars": "separate"}
    )

    assert result.is_error is False
    assert options == [{"format": "parquet", "bundle": False, "layout": "frame"}]


async def test_one_mint_posts_the_sum_option() -> None:
    """A described identity is minted under its own spec_id, with the summing option on
    the same request."""
    stored = _described_stored_definition()
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(
        handler,
        _RecordingStore(stored),
        {
            "spec_id": stored.spec_id,
            "stat_vars": "sum",
        },
    )

    assert result.is_error is False
    assert len(requests) == 1
    assert requests[0]["input"]["kind"] == "spec_id"
    assert requests[0]["input"]["spec_id"] == stored.spec_id
    assert "resolved_stat_var_dcids" not in requests[0]["input"]
    assert requests[0]["options"] == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "groupby": {"by": ["time_period"], "op": "sum"},
    }
    assert result.structured_content is not None
    assert result.structured_content["definition"]["spec_id"] == stored.spec_id
    assert "substitution" not in result.structured_content


async def test_an_unsummed_result_reports_no_summed_count() -> None:
    stored = _stored_definition()
    handler = _mint_only_handler(200, _manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["summed_stat_var_count"] is None
    assert result.structured_content["summed_stat_var_label"] is None
    assert result.structured_content["entity_labels"] == {}


async def test_a_summed_call_dfo_apis_refuses_returns_rollup_not_summable() -> None:
    stored = _stored_definition()
    detail = (
        "groupby axis 'stat_var' refused: StatVar(s) Amount_Gross, Amount_Net decode to the "
        "same values across ('crsPurpose',) but are distinct measures"
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            422,
            content=_problem_body(
                code="rollup_not_summable",
                retryable=False,
                detail=detail,
                pointer="/options/groupby",
                issues=[{"pointer": "/options/groupby", "axis": "stat_var"}],
            ),
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "stat_vars": "sum"}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "rollup_not_summable"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    remedy = "Ask about one of the series it combines instead of the total."
    assert result.structured_content["fix"] == {
        "axes": ["stat_var"],
        "detail": detail,
        "remedy": remedy,
    }
    assert text_of(result).split("\n\n")[0] == (
        "The series in this dataset can't be added into one total: a total could count "
        f"the same amount twice or merge different measures. {remedy} Repeating the call "
        'refuses the same way. A get_data call with stat_vars "separate" returns the series '
        "one by one."
    )


async def test_a_summed_operation_dfo_apis_refuses_returns_rollup_not_summable() -> None:
    stored = _stored_definition()
    poll = httpx2.Response(
        500,
        content=_problem_body(
            code="operation_failed",
            retryable=False,
            detail=f"operation {_OPERATION_ID!r} did not complete successfully: "
            "rollup_not_summable",
            cause={"code": "rollup_not_summable"},
        ),
    )

    result = await _call_get_data(
        _queued_handler(poll), _StubStore(stored), {"spec_id": stored.spec_id, "stat_vars": "sum"}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "rollup_not_summable"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    assert result.structured_content["fix"]["remedy"] == (
        "Ask about one of the series it combines instead of the total."
    )


# Breakdown rolls a code axis up to one level, gated on the capabilities document


def _breakdown_handler(
    capabilities: dict[str, Any], posted: list[dict[str, Any]], *, spec_id: str
) -> Handler:
    """Answer the capabilities read with `capabilities` and record each mint body."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json=capabilities)
        if request.url.path == "/api/datasets":
            posted.append(json.loads(request.content))
            return httpx2.Response(200, json=_manifest_response(spec_id=spec_id))
        raise AssertionError(f"unexpected call to {request.url.path}")

    return handler


async def test_an_advertised_breakdown_posts_a_levels_groupby_and_describes_the_frame() -> None:
    stored = _stored_definition()
    posted: list[dict[str, Any]] = []
    capabilities = {"capability_version": "v1", "groupby_level_axes": ["crsPurpose"]}

    result = await _call_get_data(
        _breakdown_handler(capabilities, posted, spec_id=stored.spec_id),
        _StubStore(stored),
        {"spec_id": stored.spec_id, "breakdown": _SECTOR_BREAKDOWN},
    )

    assert result.is_error is False
    assert [body["options"] for body in posted] == [
        {
            "format": "parquet",
            "bundle": False,
            "layout": "frame",
            "groupby": {
                "by": ["crsPurpose", "time_period"],
                "op": "sum",
                "levels": {"crsPurpose": 0},
            },
        }
    ]
    assert "stat_var_crsPurpose" in text_of(result)


@pytest.mark.parametrize(
    ("capabilities", "arguments", "code", "fix"),
    [
        pytest.param(
            {"capability_version": "v1", "summable_axes": ["crsPurpose"]},
            {"breakdown": _SECTOR_BREAKDOWN},
            "capability_unavailable",
            {"option": "breakdown"},
            id="not-advertised",
        ),
        pytest.param(
            {"capability_version": "v1", "groupby_level_axes": ["crsPurpose"]},
            {"breakdown": {"code_system": "crsTypeOfFlow", "level": 0}},
            "request_invalid",
            {
                "problems": [
                    "breakdown.code_system: 'crsTypeOfFlow' cannot be rolled up to a level; this deployment rolls up crsPurpose"
                ]
            },
            id="code-system-not-rolled-up",
        ),
        pytest.param(
            {"capability_version": "v1", "groupby_level_axes": ["crsPurpose"]},
            {"breakdown": _SECTOR_BREAKDOWN, "stat_vars": "sum"},
            "request_invalid",
            {
                "problems": [
                    'stat_vars: "sum" totals the whole family into one series, which leaves no code to break it down by; use "separate" with breakdown'
                ]
            },
            id="beside-sum",
        ),
    ],
)
async def test_a_breakdown_the_deployment_cannot_serve_refuses_before_any_mint(
    capabilities: dict[str, Any],
    arguments: dict[str, object],
    code: str,
    fix: dict[str, str],
) -> None:
    stored = _stored_definition()
    posted: list[dict[str, Any]] = []

    result = await _call_get_data(
        _breakdown_handler(capabilities, posted, spec_id=stored.spec_id),
        _StubStore(stored),
        {"spec_id": stored.spec_id, **arguments},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == code
    assert fix.items() <= result.structured_content["fix"].items()
    assert posted == []


def _frame_parquet(stat_vars: list[str]) -> bytes:
    """One row per StatVar, so a frame's distinct `stat_var` values tell it apart, in
    the canonical layout a version's canonical frame is in."""
    frame = Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": stat_var,
                "observationAbout": "country/KEN",
                "time_period": "2020",
                "value": 1.5,
            }
            for stat_var in stat_vars
        ],
    )
    return frame_to_parquet_bytes(frame)


async def _call_get_data_in_one_process(
    handler: Handler, store: Any, calls: list[dict[str, object]]
) -> list[CallToolResult]:
    """Every call in `calls`, in order, against one data-mcp server session."""
    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            set_store(store)
            return [
                await client.call_tool("get_data", arguments, raise_on_error=False)
                for arguments in calls
            ]


class _RawAndSummedMint:
    """apis for one spec: the raw frame under one `content_version`, and the summed
    frame under its own unless a single StatVar contributed (`sole_contributor`), when
    apis serves the raw frame's own manifest. Each version's canonical frame is its
    bytes. Records every artifact fetch."""

    def __init__(self, *, spec_id: str, sole_contributor: bool = False) -> None:
        self.spec_id = spec_id
        self.sole_contributor = sole_contributor
        raw = (
            ["dcid:Grants_Primary"]
            if sole_contributor
            else ["dcid:Grants_Primary", "dcid:Grants_Secondary"]
        )
        raw_bytes = _frame_parquet(raw)
        summed_bytes = _frame_parquet([f"dcid:{spec_id}"])
        self.raw_cv = content_version_of(raw_bytes)
        self.summed_cv = content_version_of(summed_bytes)
        self.bytes_by_cv = {self.raw_cv: raw_bytes, self.summed_cv: summed_bytes}
        self.fetched: list[str] = []

    def digest_of(self, content_version: str) -> str:
        return f"sha256:{hashlib.sha256(self.bytes_by_cv[content_version]).hexdigest()}"

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        summed = "groupby" in json.loads(request.content)["options"]
        if summed and not self.sole_contributor:
            return httpx2.Response(
                200,
                json=_summed_manifest_response(
                    spec_id=self.spec_id,
                    content_version=self.summed_cv,
                    artifact_digest=self.digest_of(self.summed_cv),
                ),
            )
        response = _manifest_response(
            spec_id=self.spec_id,
            content_version=self.raw_cv,
            artifact_digest=self.digest_of(self.raw_cv),
        )
        # A sum one StatVar contributes to keeps the raw version, under its own rendering.
        response["artifacts"][0]["rendering"] = json.loads(request.content)["options"]
        return httpx2.Response(200, json=response)

    async def fetch(self, *, content_version: str, **_kwargs: Any) -> bytes:
        self.fetched.append(content_version)
        return self.bytes_by_cv[content_version]


async def _distinct_stat_vars(frame_store: InMemoryMaterialisationStore, ref: FrameRef) -> set[str]:
    stored_frame = await frame_store.get(ref)
    assert stored_frame is not None
    frame, _trace = stored_frame
    return set(frame.table.column("stat_var").to_pylist())


@pytest.mark.parametrize(
    "order", [("separate", "sum"), ("sum", "separate")], ids=["raw-then-summed", "summed-then-raw"]
)
async def test_raw_and_summed_calls_for_one_spec_register_two_distinct_frames(
    monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    """The frame store is insert-only and keyed on `{spec_id, content_version}`: the
    raw frame is the raw version's canonical frame under its pair, and the summed
    frame, which apis minted as a version of its own, is held under the pair
    naming its groupby, whichever call comes first. The summed frame's family ref
    marks it summed, with no warning or description."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _RawAndSummedMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    _serve_canonical_frames(monkeypatch, upstream.bytes_by_cv)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    results = await _call_get_data_in_one_process(
        upstream.handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id, "stat_vars": reading} for reading in order],
    )

    assert [r.is_error for r in results] == [False, False]
    cv_by_reading = {
        reading: result.structured_content["content_version"]
        for reading, result in zip(order, results, strict=True)
        if result.structured_content is not None
    }
    assert cv_by_reading == {"separate": upstream.raw_cv, "sum": upstream.summed_cv}
    summed_counts = {
        reading: result.structured_content["summed_stat_var_count"]
        for reading, result in zip(order, results, strict=True)
        if result.structured_content is not None
    }
    assert summed_counts == {"separate": None, "sum": 2}
    assert sorted(upstream.fetched) == sorted([upstream.raw_cv, upstream.summed_cv])
    raw_ref = FrameRef(spec_id=stored.spec_id, content_version=upstream.raw_cv)
    summed_ref = frame_ref_for(
        spec_id=stored.spec_id,
        content_version=upstream.summed_cv,
        groupby=_SUM_GROUPBY,
        artifact_digest=upstream.digest_of(upstream.summed_cv),
    )
    summed_content = results[order.index("sum")].structured_content
    assert summed_content is not None
    assert summed_content["frame_ref"] == summed_ref.model_dump(mode="json")
    assert (
        await frame_store.get(FrameRef(spec_id=stored.spec_id, content_version=upstream.summed_cv))
        is None
    )
    assert await _distinct_stat_vars(frame_store, raw_ref) == {
        "dcid:Grants_Primary",
        "dcid:Grants_Secondary",
    }
    assert await _distinct_stat_vars(frame_store, summed_ref) == {f"dcid:{stored.spec_id}"}


def _breakdown_frame_parquet(*, spec_id: str, sectors: list[str]) -> bytes:
    """apis' frame for a `groupby.levels` roll-up: one row per sector, every row's
    `stat_var` the family ref, and `stat_var_crsPurpose` the sector's label."""
    table = pa.table(
        {
            "stat_var": pa.array([f"dcid:{spec_id}"] * len(sectors), type=pa.string()),
            "observationAbout": pa.array(["country/KEN"] * len(sectors), type=pa.string()),
            "stat_var_crsPurpose": pa.array(sectors, type=pa.string()),
            "time_period": pa.array(["2020"] * len(sectors), type=pa.string()),
            "value": pa.array([1.5] * len(sectors), type=pa.float64()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


async def test_a_breakdown_frame_registers_under_its_own_pair_with_the_code_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A breakdown frame reaches the store under the pair naming the roll-up's groupby
    and the `content_version` apis minted for it, with `stat_var_crsPurpose` as a
    role column and one StatVar."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    raw = _RawAndSummedMint(spec_id=stored.spec_id)
    breakdown_cv = "cv_" + "c" * 32
    breakdown_bytes = _breakdown_frame_parquet(
        spec_id=stored.spec_id,
        sectors=["Social infrastructure and services", "Humanitarian aid"],
    )
    breakdown_digest = f"sha256:{hashlib.sha256(breakdown_bytes).hexdigest()}"

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json={"groupby_level_axes": ["crsPurpose"]})
        options = json.loads(request.content)["options"]
        if "groupby" not in options:
            return raw.handler(request)
        response = _manifest_response(
            spec_id=stored.spec_id, content_version=breakdown_cv, artifact_digest=breakdown_digest
        )
        response["artifacts"][0]["rendering"] = options
        return httpx2.Response(200, json=response)

    async def fetch(*, content_version: str, **_kwargs: Any) -> bytes:
        if content_version == breakdown_cv:
            return breakdown_bytes
        return await raw.fetch(content_version=content_version)

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    _serve_canonical_frames(monkeypatch, raw.bytes_by_cv)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    separate, broken_down = await _call_get_data_in_one_process(
        handler,
        _StubStore(stored),
        [
            {"spec_id": stored.spec_id},
            {"spec_id": stored.spec_id, "breakdown": _SECTOR_BREAKDOWN},
        ],
    )

    assert separate.is_error is False
    assert broken_down.is_error is False
    content = broken_down.structured_content
    assert content is not None
    ref = frame_ref_for(
        spec_id=stored.spec_id,
        content_version=breakdown_cv,
        groupby=_SECTOR_BREAKDOWN_GROUPBY,
        artifact_digest=breakdown_digest,
    )
    assert content["frame_ref"] == ref.model_dump(mode="json")
    assert content["role_keys"] == ["observationAbout", "stat_var_crsPurpose"]
    assert content["stat_var_count"] == 1
    assert await _distinct_stat_vars(frame_store, ref) == {f"dcid:{stored.spec_id}"}


async def test_a_breakdown_apis_renders_again_is_a_new_frame_the_publisher_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apis renders a breakdown's code cells another way (a label, then the code's dcid)
    under the same `content_version` and rendering, linking a new artifact. With the
    store warm from the first `get_data`, the second names a new frame held from the new
    artifact, and the store read a publication makes (`MaterialisationStore.open`) of that
    frame holds the new cells. The first frame stays as it was."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    breakdown_cv = "cv_" + "c" * 32
    rendered = [
        _breakdown_frame_parquet(spec_id=stored.spec_id, sectors=["Humanitarian aid"]),
        _breakdown_frame_parquet(spec_id=stored.spec_id, sectors=["crsPurpose/700"]),
    ]
    served = iter(rendered)
    fetched: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json={"groupby_level_axes": ["crsPurpose"]})
        response = _manifest_response(
            spec_id=stored.spec_id,
            content_version=breakdown_cv,
            artifact_digest=digest_of(next(served)),
        )
        response["artifacts"][0]["rendering"] = json.loads(request.content)["options"]
        return httpx2.Response(200, json=response)

    async def fetch(*, artifact_digest: str, **_: Any) -> bytes:
        fetched.append(artifact_digest)
        return next(data for data in rendered if digest_of(data) == artifact_digest)

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    first, second = await _call_get_data_in_one_process(
        handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id, "breakdown": _SECTOR_BREAKDOWN}] * 2,
    )

    assert [result.is_error for result in (first, second)] == [False, False]
    assert first.structured_content is not None
    assert second.structured_content is not None
    refs = [
        FrameRef.model_validate(result.structured_content["frame_ref"])
        for result in (first, second)
    ]
    assert refs == [
        frame_ref_for(
            spec_id=stored.spec_id,
            content_version=breakdown_cv,
            groupby=_SECTOR_BREAKDOWN_GROUPBY,
            artifact_digest=digest_of(data),
        )
        for data in rendered
    ]
    assert fetched == [digest_of(data) for data in rendered]
    cells = []
    for ref in refs:
        held = await frame_store.open(ref)
        assert held is not None
        frame, _trace = await held.read(max_rows=10)
        cells.append(frame.table.column("stat_var_crsPurpose").to_pylist())
    assert cells == [["Humanitarian aid"], ["crsPurpose/700"]]


async def test_a_file_apis_lists_only_as_incomplete_is_read_under_its_own_digest_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apis links a file whose graph read failed under its rendering plus
    `metadata: "incomplete"`, and lists it alone. With the store warm from a complete
    file, `get_data` reads the incomplete one under its own digest and warns, and a
    later complete file is a frame of its own."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    breakdown_cv = "cv_" + "c" * 32
    rendered = [
        _breakdown_frame_parquet(spec_id=stored.spec_id, sectors=["Humanitarian aid"]),
        _breakdown_frame_parquet(spec_id=stored.spec_id, sectors=["crsPurpose/700"]),
        _breakdown_frame_parquet(spec_id=stored.spec_id, sectors=["Emergency response"]),
    ]
    incomplete = [False, True, False]
    served = iter(zip(rendered, incomplete, strict=True))

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json={"groupby_level_axes": ["crsPurpose"]})
        data, metadata_incomplete = next(served)
        response = _manifest_response(
            spec_id=stored.spec_id, content_version=breakdown_cv, artifact_digest=digest_of(data)
        )
        rendering = json.loads(request.content)["options"]
        if metadata_incomplete:
            rendering = {**rendering, "metadata": "incomplete"}
        response["artifacts"][0]["rendering"] = rendering
        return httpx2.Response(200, json=response)

    async def fetch(*, artifact_digest: str, **_: Any) -> bytes:
        return next(data for data in rendered if digest_of(data) == artifact_digest)

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    results = await _call_get_data_in_one_process(
        handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id, "breakdown": _SECTOR_BREAKDOWN}] * 3,
    )

    assert [result.is_error for result in results] == [False, False, False]
    contents = [result.structured_content for result in results]
    assert all(content is not None for content in contents)
    assert [FrameRef.model_validate(content["frame_ref"]) for content in contents if content] == [
        frame_ref_for(
            spec_id=stored.spec_id,
            content_version=breakdown_cv,
            groupby=_SECTOR_BREAKDOWN_GROUPBY,
            artifact_digest=digest_of(data),
        )
        for data in rendered
    ]
    assert [
        [warning["code"] for warning in content["warnings"]] for content in contents if content
    ] == [[], [get_data_mint.INCOMPLETE_METADATA_WARNING], []]
    incomplete = get_data_mint._incomplete_metadata_warning().message
    assert incomplete in text_of(results[1])
    assert incomplete not in text_of(results[2])


async def test_a_sole_contributor_summed_call_returns_the_raw_frame_without_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one StatVar holding rows, apis answers a summed request with the raw
    frame's own `content_version` and no `stat_vars_summed` warning. The sum keeps the
    raw version, so its rendering is held under the pair naming its groupby, apart
    from the raw version's canonical frame."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _RawAndSummedMint(spec_id=stored.spec_id, sole_contributor=True)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    _serve_canonical_frames(monkeypatch, upstream.bytes_by_cv)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    raw, summed = await _call_get_data_in_one_process(
        upstream.handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id}, {"spec_id": stored.spec_id, "stat_vars": "sum"}],
    )

    assert raw.is_error is False
    assert summed.is_error is False
    assert summed.structured_content is not None
    assert summed.structured_content["content_version"] == upstream.raw_cv
    assert summed.structured_content["summed_stat_var_count"] is None
    assert upstream.fetched == [upstream.raw_cv, upstream.raw_cv]
    raw_ref = FrameRef(spec_id=stored.spec_id, content_version=upstream.raw_cv)
    summed_ref = frame_ref_for(
        spec_id=stored.spec_id,
        content_version=upstream.raw_cv,
        groupby=_SUM_GROUPBY,
        artifact_digest=upstream.digest_of(upstream.raw_cv),
    )
    assert summed.structured_content["frame_ref"] == summed_ref.model_dump(mode="json")
    assert summed_ref != raw_ref
    assert await _distinct_stat_vars(frame_store, raw_ref) == {"dcid:Grants_Primary"}
    assert await _distinct_stat_vars(frame_store, summed_ref) == {"dcid:Grants_Primary"}


# Place types: a spec that names no place asks for each place's types.


@pytest.mark.parametrize(
    "identity",
    [
        {},
        {"entities": {"destination": ["country/KEN"]}, "open_roles": ["origin"]},
        {"entities": {}, "open_roles": ["origin"]},
        {"entities": {}},
    ],
    ids=["place", "named-and-open-axes", "dac1-open-donor-axis", "no-role"],
)
@pytest.mark.parametrize(
    ("stat_vars", "groupby"),
    [("separate", None), ("sum", {"by": ["time_period"], "op": "sum"})],
)
async def test_place_types_asks_for_the_default_enrichment(
    identity: dict[str, Any], stat_vars: str, groupby: dict[str, Any] | None
) -> None:
    # apis adds the enrichment the version's own role columns take to every default
    # column, so the decoded `stat_var_<code system>` columns stay, and the identity
    # chooses nothing.
    stored = _stored_definition(**identity)
    options: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(
        handler,
        _StubStore(stored),
        {"spec_id": stored.spec_id, "stat_vars": stat_vars, "place_types": True},
    )

    assert result.is_error is False
    assert options == [
        {
            "format": "parquet",
            "bundle": False,
            "layout": "frame",
            **({} if groupby is None else {"groupby": groupby}),
            "enrichment": "default",
        }
    ]


async def test_place_types_names_every_party_kind_a_flow_frame_can_hold() -> None:
    """A kind the description leaves out is one an outside model meets as a bare token."""
    async with Client(mcp) as client:
        (tool,) = [tool for tool in await client.list_tools() if tool.name == "get_data"]

    description = tool.input_schema["properties"]["place_types"]["description"]
    assert {kind for kind in PARTY_KINDS if kind not in description} == set()


async def test_a_call_without_place_types_sends_no_columns() -> None:
    stored = _stored_definition()
    options: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    assert "columns" not in options[0]


def _column_unknown(*, served: list[str], truncated: bool = False) -> httpx2.Response:
    """apis' 422 for an `options.columns` token the table lacks, listing what it serves."""
    return httpx2.Response(
        422,
        json={
            "type": "/codes/column_unknown",
            "title": "Column Unknown",
            "status": 422,
            "detail": "column 'financingRecipient_type' is not present on this table",
            "code": "column_unknown",
            "pointer": "/options/columns",
            "alternatives": [{"ref": ref, "label": ref} for ref in served],
            "truncated": truncated,
            "retryable": False,
        },
    )


def _failed_operation_column_unknown(
    *,
    served: list[str],
    pointer: str = "/options/columns",
    truncated: bool = False,
) -> httpx2.Response:
    """An operation failure that records apis' column refusal as its cause."""
    return httpx2.Response(
        500,
        json={
            "type": "/codes/operation_failed",
            "status": 500,
            "code": "operation_failed",
            "pointer": pointer,
            "alternatives": [{"ref": ref, "label": ref} for ref in served],
            "truncated": truncated,
            "retryable": False,
            "cause": {"code": "column_unknown"},
        },
    )


@pytest.mark.parametrize("queued", [False, True], ids=["direct", "terminal-operation"])
@pytest.mark.parametrize(
    ("pointer", "alternatives"),
    [
        ("/input/spec_id", [{"ref": "stat_var", "label": "stat_var"}]),
        ("/options/columns", [{"label": "stat_var"}]),
    ],
    ids=["wrong-pointer", "malformed-alternatives"],
)
async def test_an_ineligible_nonflow_place_type_refusal_is_relayed_without_a_retry(
    queued: bool, pointer: str, alternatives: list[dict[str, str]]
) -> None:
    stored = _stored_definition(entities={"recipient": ["country/KEN"]})
    posts: list[httpx2.Request] = []

    def refusal() -> httpx2.Response:
        if queued:
            return httpx2.Response(
                500,
                json={
                    "type": "/codes/operation_failed",
                    "status": 500,
                    "code": "operation_failed",
                    "pointer": pointer,
                    "alternatives": alternatives,
                    "truncated": False,
                    "retryable": False,
                    "cause": {"code": "column_unknown"},
                },
            )
        return httpx2.Response(
            422,
            json={
                "type": "/codes/column_unknown",
                "status": 422,
                "code": "column_unknown",
                "pointer": pointer,
                "alternatives": alternatives,
                "truncated": False,
                "retryable": False,
            },
        )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posts.append(request)
            if not queued:
                return refusal()
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "failed",
                        "poll": _OPERATION_POLL_PATH,
                    }
                },
            )
        assert request.url.path == _OPERATION_POLL_PATH
        return refusal()

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["upstream_code"] == "column_unknown"
    assert len(posts) == 1


@pytest.mark.parametrize(
    ("pointer", "truncated"),
    [("/input/spec_id", False), ("/options/columns", True)],
    ids=["pointer-ineligible", "truncated"],
)
async def test_an_ineligible_polled_column_refusal_is_relayed_without_a_retry(
    pointer: str, truncated: bool
) -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    posts: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posts.append(request)
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "failed",
                        "poll": _OPERATION_POLL_PATH,
                    }
                },
            )
        assert request.url.path == _OPERATION_POLL_PATH
        return _failed_operation_column_unknown(
            served=["financingProvider_type", "financingProvider_party_kind"],
            pointer=pointer,
            truncated=truncated,
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content["upstream_code"] == "column_unknown"
    assert len(posts) == 1


async def test_a_polled_column_refusal_with_malformed_alternatives_is_relayed() -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    posts: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posts.append(request)
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "failed",
                        "poll": _OPERATION_POLL_PATH,
                    }
                },
            )
        assert request.url.path == _OPERATION_POLL_PATH
        return httpx2.Response(
            500,
            json={
                "type": "/codes/operation_failed",
                "status": 500,
                "code": "operation_failed",
                "pointer": "/options/columns",
                "alternatives": [{"label": "financingProvider_type"}],
                "truncated": False,
                "retryable": False,
                "cause": {"code": "column_unknown"},
            },
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert result.structured_content["upstream_code"] == "column_unknown"
    assert len(posts) == 1


@pytest.mark.parametrize(
    "served",
    [
        ["stat_var", "financingProvider", "financingProvider_type", "value"],
        ["stat_var", "observationAbout_type", "value"],
    ],
    ids=["party-types-only", "place-type-only"],
)
async def test_place_types_a_flow_table_serving_no_kind_is_refused(served: list[str]) -> None:
    # A server without kinds answers `kind` with 422 `column_unknown`. A flow frame
    # without kinds would let a sum count party totals beside their parties.
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=served)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


@pytest.mark.parametrize(
    "served",
    [
        ["financingProvider_party_kind"],
        ["financingProvider_type"],
    ],
    ids=["present-role-without-type", "missing-qualified-kind"],
)
async def test_incomplete_remaining_flow_metadata_is_relayed_without_a_retry(
    served: list[str],
) -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=served)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


async def test_a_column_unknown_with_malformed_alternatives_is_relayed_without_a_retry() -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(
            422,
            json={
                "type": "/codes/column_unknown",
                "status": 422,
                "code": "column_unknown",
                "pointer": "/options/columns",
                "alternatives": [{"label": "financingProvider_type"}],
                "truncated": False,
            },
        )

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


async def test_a_column_unknown_listing_a_truncated_set_is_refused_without_a_retry() -> None:
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _column_unknown(served=["financingProvider_type"], truncated=True)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is True
    assert len(calls) == 1


class _PlainAndTypedMint:
    """apis for one place-subject spec: the default columns, or the place-type
    column added when `options.enrichment` asks for the default enrichment, both under
    one `content_version` (apis keeps it across renderings), each its own artifact. A
    plain mint's manifest lists both renderings, the one not requested first; an
    enrichment's lists the rendering it resolved to alone, as apis' mint and done
    operation list only the requested rendering beside the statistics. Records every
    artifact fetch as `(content_version, artifact_digest)`."""

    def __init__(self, *, spec_id: str) -> None:
        self.spec_id = spec_id
        places = ["Earth", "country/USA", "geoId/06"]
        plain = {
            "stat_var": pa.array(["dcid:Test"] * 3, type=pa.string()),
            "observationAbout": pa.array(places, type=pa.string()),
            "time_period": pa.array(["2023"] * 3, type=pa.string()),
            "value": pa.array([105.0, 27.0, 3.9], type=pa.float64()),
        }
        typed = plain | {
            "observationAbout_type": pa.array(
                ["Place", "Country", "AdministrativeArea1,State"], type=pa.string()
            )
        }
        self.bytes_by_digest: dict[str, bytes] = {}
        self.digest_by_rendering: dict[bool, str] = {}
        for is_typed, columns in ((False, plain), (True, typed)):
            buf = io.BytesIO()
            pq.write_table(pa.table(columns), buf)
            digest = f"sha256:{hashlib.sha256(buf.getvalue()).hexdigest()}"
            self.bytes_by_digest[digest] = buf.getvalue()
            self.digest_by_rendering[is_typed] = digest
        # The version's canonical frame: the plain rows in the canonical layout.
        self.canonical = frame_to_parquet_bytes(
            Frame.build(
                role_keys=["observationAbout"],
                rows=[
                    {
                        "stat_var": "dcid:Test",
                        "observationAbout": place,
                        "time_period": "2023",
                        "value": value,
                    }
                    for place, value in zip(places, [105.0, 27.0, 3.9], strict=True)
                ],
            )
        )
        self.bytes_by_digest[digest_of(self.canonical)] = self.canonical
        self.content_version = content_version_of(self.canonical)
        self.fetched: list[tuple[str, str]] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        is_typed = "enrichment" in json.loads(request.content)["options"]
        response = _manifest_response(spec_id=self.spec_id, content_version=self.content_version)
        response["coverage"]["dimensions"] = [{"count": 3, "label": "observationAbout"}]
        plain = response["artifacts"][0]
        renderings = {
            False: plain["rendering"],
            True: plain["rendering"] | {"columns": ["observationAbout_type"]},
        }
        response["artifacts"] = [
            plain
            | {"artifact_digest": self.digest_by_rendering[typed], "rendering": renderings[typed]}
            for typed in ((True,) if is_typed else (True, False))
        ]
        return httpx2.Response(200, json=response)

    async def fetch(self, *, content_version: str, artifact_digest: str, **_: Any) -> bytes:
        self.fetched.append((content_version, artifact_digest))
        return self.bytes_by_digest[artifact_digest]


async def _mint_recorded_root(
    handler: Handler, stored: StoredDefinition, record: MintRecord
) -> RootMint | QueuedOperation | ToolResult:
    """`mint_recorded_root` for `record` against `handler` as apis."""
    async with _client(answering_nodes(handler)) as upstream:
        client_holder.set_client(upstream)
        set_store(_StubStore(stored))
        return await get_data_mint.mint_recorded_root(record, deadline=CallDeadline.after(165.0))


async def test_a_recorded_root_is_minted_again_with_its_options_and_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _PlainAndTypedMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return upstream.handler(request)

    options = {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "columns": ["observationAbout_type"],
    }
    scope = {"window": {"kind": "all"}}
    older = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    record = MintRecord(frame=older, dataset=older, options=options, scope=scope)

    minted = await _mint_recorded_root(handler, stored, record)

    assert isinstance(minted, RootMint)
    (body,) = sent
    assert body["options"] == options
    assert body["input"]["spec_id"] == stored.spec_id
    assert body["input"]["scope"] == scope
    dataset = FrameRef(spec_id=stored.spec_id, content_version=upstream.content_version)
    assert minted.dataset == dataset
    assert minted.frame == frame_ref_for(
        spec_id=stored.spec_id,
        content_version=upstream.content_version,
        columns=("observationAbout_type",),
        artifact_digest=upstream.digest_by_rendering[True],
    )
    assert await frame_store.get(minted.frame) is not None
    assert await frame_store.get_mint_record(minted.frame) == MintRecord(
        frame=minted.frame,
        dataset=dataset,
        options=options,
        scope=scope,
        stat_var_count=1,
        artifact_digest=upstream.digest_by_rendering[True],
    )


async def test_the_record_of_a_bare_read_is_minted_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    async def degraded(*, manifest: Manifest, **_: Any):
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    read = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    await record_bare_read(read.spec_id, read.content_version, logger=logging.getLogger("caller"))
    record = await frame_store.get_mint_record(read)
    assert record is not None

    await _mint_recorded_root(handler, stored, record)

    assert sent == [dict(DEFAULT_MINT_OPTIONS)]


async def test_a_queued_root_mint_returns_at_once_and_a_repeat_rejoins_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _PlainAndTypedMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    _serve_canonical_frames(monkeypatch, {upstream.content_version: upstream.canonical})
    set_frame_store(InMemoryMaterialisationStore())
    submitted: list[bytes] = []
    answers = [
        httpx2.Response(
            202,
            json={
                "operation": {
                    "operation_id": _OPERATION_ID,
                    "status": "pending",
                    "retry_after_ms": 1500,
                }
            },
        )
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        # A poll of the operation would be a wait, and is refused here.
        assert request.url.path == "/api/datasets"
        submitted.append(request.content)
        return answers.pop(0) if answers else upstream.handler(request)

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    record = MintRecord(
        frame=root,
        dataset=root,
        options={"format": "parquet", "bundle": False, "layout": "frame"},
    )

    queued = await _mint_recorded_root(handler, stored, record)
    again = await _mint_recorded_root(handler, stored, record)

    assert queued == QueuedOperation(
        operation_id=_OPERATION_ID, status="pending", retry_after_s=1.5
    )
    assert isinstance(again, RootMint)
    # The repeat is the same request, which apis answers from the operation it holds.
    assert submitted[0] == submitted[1]
    assert len(submitted) == 2


@pytest.mark.parametrize(
    ("entities", "recorded"),
    [
        (
            {"origin": ["country/FRA"]},
            {"format": "parquet", "columns": ["financingProvider_type", "financingRecipient_type"]},
        ),
        ({"origin": ["country/FRA"]}, {"format": "parquet", "columns": ["party_kind"]}),
        ({"origin": ["country/FRA"]}, {"format": "parquet"}),
        (
            {"origin": ["country/FRA"]},
            {"format": "parquet", "groupby": {"by": ["time_period", "stat_var"], "op": "sum"}},
        ),
        ({"recipient": ["country/KEN"]}, {"format": "parquet"}),
    ],
    ids=[
        "flow-party-types",
        "flow-kind-without-class-and-whole",
        "flow-no-columns",
        "flow-groupby-by-unsorted",
        "place-no-columns",
    ],
)
async def test_a_recorded_root_is_minted_again_with_its_options_as_recorded(
    monkeypatch: pytest.MonkeyPatch,
    entities: dict[str, list[str]],
    recorded: dict[str, Any],
) -> None:
    """A replay reproduces the recipe it was given: the runner reads the root with
    the rendering its recipe records, so the replayed recipe's normal form, which
    names each root's options, is the stored one."""
    stored = _stored_definition(entities=entities)
    registered: list[Mapping[str, Any]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        registered.append(options)
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [recorded]
    assert registered == [recorded]


async def test_a_root_recorded_with_columns_in_another_order_is_minted_with_them_sorted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dfo-apis reads a root's frame-layout file under its columns sorted, so a record
    minted before get_data sorted them replays the sorted file its root reads."""
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    registered: list[Mapping[str, Any]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        registered.append(options)
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    recorded = {
        "format": "parquet",
        "layout": "frame",
        "columns": ["party_kind", "party_class", "party_whole", "party_kind"],
    }
    sorted_options = recorded | {"columns": ["party_class", "party_kind", "party_whole"]}
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [sorted_options]
    assert registered == [sorted_options]


async def test_a_recorded_unsorted_groupby_reads_the_artifact_apis_rendered_for_that_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apis renders a mint under its options as sent, `groupby.by` in the order given
    (dfo-apis `render.artifact_rendering`), so a pair lists one artifact for each `by`
    order a caller sent. A root recorded with an unsorted `by` is sent with that order
    and reads the artifact rendered for it, not the sorted one beside it."""
    stored = _stored_definition(entities={"origin": ["country/FRA"]})
    unsorted = {"by": ["time_period", "stat_var"], "op": "sum"}
    recorded = {"bundle": False, "format": "parquet", "layout": "frame", "groupby": unsorted}
    read: list[list[str]] = []

    async def degraded(*, manifest: Manifest, options: Mapping[str, Any], **_: Any):
        read.append([artifact.artifact_digest for artifact in manifest.artifacts])
        return MaterialisationOutcome(
            status="degraded", attempts=1, degraded_reason="fetch", frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    sent: list[dict[str, Any]] = []
    as_sent, as_sorted = "sha256:" + "3" * 64, "sha256:" + "4" * 64

    def handler(request: httpx2.Request) -> httpx2.Response:
        options = json.loads(request.content)["options"]
        sent.append(options)
        response = _manifest_response(spec_id=stored.spec_id)
        (artifact,) = response["artifacts"]
        response["artifacts"] = [
            {
                **artifact,
                "artifact_digest": as_sorted,
                "rendering": options | {"groupby": {**unsorted, "by": sorted(unsorted["by"])}},
            },
            {**artifact, "artifact_digest": as_sent, "rendering": options},
        ]
        return httpx2.Response(200, json=response)

    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [recorded]
    assert read == [[as_sent]]


@pytest.mark.parametrize(
    "recorded_columns", [list(KIND_COLUMNS), ["party_kind"]], ids=["kinds", "kind-alone"]
)
async def test_a_recorded_root_without_party_totals_is_minted_again_with_the_option(
    monkeypatch: pytest.MonkeyPatch, recorded_columns: list[str]
) -> None:
    # The option is apis': the replay sends it as recorded, its columns too, and the
    # record of the new pair keeps it.
    stored = _stored_definition(**_FLOW_OPEN_PROVIDER)
    registered: list[Mapping[str, Any]] = []

    async def registered_as_asked(
        *, manifest: Manifest, options: Mapping[str, Any], **_: Any
    ) -> MaterialisationOutcome:
        registered.append(options)
        return MaterialisationOutcome(
            status="registered",
            attempts=1,
            frame_ref=mint_pair(manifest),
            stat_var_count=1,
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", registered_as_asked)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content)["options"])
        return httpx2.Response(
            200, json=_manifest_response(spec_id=stored.spec_id, content_version="cv_" + "2" * 32)
        )

    recorded = {"format": "parquet", "columns": recorded_columns, "without_party_totals": True}
    expected = recorded
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)

    minted = await _mint_recorded_root(
        handler, stored, MintRecord(frame=root, dataset=root, options=recorded)
    )

    assert sent == [expected]
    assert registered == [expected]
    assert isinstance(minted, RootMint)


@pytest.mark.parametrize(
    ("entities", "columns"),
    [
        ({"recipient": ["country/KEN"]}, ["observationAbout_type"]),
        ({"origin": ["country/FRA"]}, ["kind"]),
    ],
    ids=["place-type", "retired-kind-token"],
)
@pytest.mark.parametrize("queued", [False, True], ids=["direct", "terminal-operation"])
async def test_a_recorded_column_apis_refuses_is_sent_as_recorded_and_refused_under_its_code(
    queued: bool, entities: dict[str, list[str]], columns: list[str]
) -> None:
    """A recorded token apis no longer reads, such as the retired `kind`, is sent as
    recorded once and refused under apis' `column_unknown`."""
    stored = _stored_definition(entities=entities)
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    posts: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            posts.append(json.loads(request.content)["options"])
            if not queued:
                return _column_unknown(served=["stat_var", "entity", "value"])
            return httpx2.Response(
                202,
                json={
                    "operation": {
                        "operation_id": _OPERATION_ID,
                        "status": "failed",
                        "poll": _OPERATION_POLL_PATH,
                    }
                },
            )
        assert request.url.path == _OPERATION_POLL_PATH
        return _failed_operation_column_unknown(served=["stat_var", "entity", "value"])

    result = await _mint_recorded_root(
        handler,
        stored,
        MintRecord(
            frame=root,
            dataset=root,
            options={"format": "parquet", "columns": columns},
        ),
    )

    assert isinstance(result, ToolResult)
    assert result.structured_content["upstream_code"] == "column_unknown"
    assert posts == [{"format": "parquet", "columns": columns}]


async def test_a_root_whose_frame_could_not_be_fetched_refuses_with_a_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = _stored_definition()

    async def degraded(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="degraded",
            attempts=3,
            degraded_reason="fetch",
            frame_ref=mint_pair(manifest),
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", degraded)
    root = FrameRef(spec_id=stored.spec_id, content_version="cv_" + "1" * 32)
    record = MintRecord(frame=root, dataset=root, options={"format": "parquet"})

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_manifest_response(spec_id=stored.spec_id))

    refused = await _mint_recorded_root(handler, stored, record)

    assert isinstance(refused, ToolResult)
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_mode"] == "retry_after_delay"


@pytest.mark.parametrize(
    "order", [(False, True), (True, False)], ids=["plain-then-typed", "typed-then-plain"]
)
async def test_a_typed_and_a_plain_read_of_one_mint_are_two_frames(
    monkeypatch: pytest.MonkeyPatch, order: tuple[bool, bool]
) -> None:
    """apis answers both renderings under one `{spec_id, content_version}`. The
    store is insert-only, so under one key whichever was stored first would be served
    to the other. The plain frame keeps the mint's pair, so a frame stored before
    renderings had their own identity still resolves, and the typed frame is held
    under a `content_version` of its own. Each is fetched once, under the mint's pair."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition()
    upstream = _PlainAndTypedMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    _serve_canonical_frames(monkeypatch, {upstream.content_version: upstream.canonical})
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    results = await _call_get_data_in_one_process(
        upstream.handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id, "place_types": is_typed} for is_typed in order],
    )

    assert [r.is_error for r in results] == [False, False]
    content = {
        is_typed: result.structured_content
        for is_typed, result in zip(order, results, strict=True)
        if result.structured_content is not None
    }
    plain_ref = FrameRef.model_validate(content[False]["frame_ref"])
    typed_ref = FrameRef.model_validate(content[True]["frame_ref"])
    assert plain_ref == FrameRef(spec_id=stored.spec_id, content_version=upstream.content_version)
    assert typed_ref.spec_id == stored.spec_id
    assert typed_ref.content_version != upstream.content_version
    # The manifest stays apis' document, naming the materialisation its artifacts
    # are read under.
    assert {c["content_version"] for c in content.values()} == {upstream.content_version}
    assert content[False]["role_keys"] == ["observationAbout"]
    assert content[True]["role_keys"] == ["observationAbout", "observationAbout_type"]
    assert sorted(upstream.fetched) == sorted(
        [
            (upstream.content_version, digest_of(upstream.canonical)),
            (upstream.content_version, upstream.digest_by_rendering[True]),
        ]
    )
    assert _frame_ref(results[order.index(True)])["content_version"] == typed_ref.content_version
    plain_frame = await frame_store.get(plain_ref)
    typed_frame = await frame_store.get(typed_ref)
    assert plain_frame is not None
    assert typed_frame is not None
    # Each frame's mint record sits under the frame's own pair and names apis'.
    dataset = FrameRef(spec_id=stored.spec_id, content_version=upstream.content_version)
    plain_options = {"format": "parquet", "bundle": False, "layout": "frame"}
    assert await frame_store.get_mint_record(plain_ref) == MintRecord(
        frame=plain_ref, dataset=dataset, options=plain_options, stat_var_count=1
    )
    assert await frame_store.get_mint_record(typed_ref) == MintRecord(
        frame=typed_ref,
        dataset=dataset,
        options=plain_options | {"columns": ["observationAbout_type"]},
        stat_var_count=1,
        artifact_digest=upstream.digest_by_rendering[True],
    )
    assert "observationAbout_type" not in plain_frame[0].columns
    assert typed_frame[0].table.column("observationAbout_type").to_pylist() == [
        "Place",
        "Country",
        "AdministrativeArea1,State",
    ]


_FLOW_OPEN_PROVIDER = {"entities": {"destination": ["country/KEN"]}, "open_roles": ["origin"]}
_PLACE_SPEC = {"entities": {"recipient": ["country/KEN"]}}


@pytest.mark.parametrize(
    ("identity", "arguments", "columns", "enriched", "cut"),
    [
        (_FLOW_OPEN_PROVIDER, {"without_party_totals": True}, list(KIND_COLUMNS), False, True),
        (_FLOW_OPEN_PROVIDER, {"place_types": True}, None, True, False),
        (
            _FLOW_OPEN_PROVIDER,
            {"without_party_totals": True, "place_types": True},
            None,
            True,
            True,
        ),
        (_FLOW_OPEN_PROVIDER, {}, None, False, False),
        (_PLACE_SPEC, {"without_party_totals": True}, list(KIND_COLUMNS), False, True),
        (_PLACE_SPEC, {"without_party_totals": True, "place_types": True}, None, True, True),
    ],
    ids=[
        "flow-totals-only",
        "flow-types-only",
        "flow-both",
        "flow-neither",
        "place-totals-only",
        "place-both",
    ],
)
async def test_without_party_totals_sends_the_option_with_the_kinds_whatever_the_identity(
    monkeypatch: pytest.MonkeyPatch,
    identity: dict[str, Any],
    arguments: dict[str, Any],
    columns: list[str] | None,
    enriched: bool,
    cut: bool,
) -> None:
    stored = _stored_definition(**identity)
    registered: list[Mapping[str, Any]] = []

    async def record(
        *, manifest: Manifest, options: Mapping[str, Any], **_: Any
    ) -> MaterialisationOutcome:
        registered.append(options)
        return MaterialisationOutcome(
            status="registered", attempts=0, frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(get_data_mint, "materialise_and_register", record)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options = json.loads(request.content)["options"]
        sent.append(options)
        response = _manifest_response(spec_id=stored.spec_id)
        response["artifacts"][0]["rendering"] = _apis_rendering(
            options, response["coverage"]["dimensions"]
        )
        return httpx2.Response(200, json=response)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, **arguments}
    )

    assert result.is_error is False, result.structured_content
    assert [sent_options.get("columns") for sent_options in sent] == [columns]
    # Sorted, the order apis reads a root's file under, so the file the mint links is
    # the one a root of its frame reads.
    for sent_options in sent:
        sent_columns = sent_options.get("columns")
        assert sent_columns is None or sent_columns == sorted(set(sent_columns))
    assert [sent_options.get("enrichment") for sent_options in sent] == [
        "default" if enriched else None
    ]
    # Sent only when true, as apis records it in a rendering only then.
    assert [sent_options.get("without_party_totals") for sent_options in sent] == [
        True if cut else None
    ]
    # The stub's coverage counts no typed role, so the enrichment resolves to no columns.
    assert registered == [
        {key: value for key, value in options.items() if key != "enrichment"} for options in sent
    ]


class _FlowMint:
    """apis for a flow spec with an open provider side and a named recipient. Its frame
    holds single parties, group totals, a residual and a party of no kind. A mint with
    `options.without_party_totals` answers as apis cuts it: the rows of the providers of
    kind `total` left out, under a version of its own (`CUT_VERSION`) whose coverage counts
    the rows kept and whose trace lists the totals left out. The artifact of each mint is the
    rendering it asked for. Records every artifact fetch."""

    # provider, provider kind
    PROVIDERS: ClassVar[list[tuple[str, str | None]]] = [
        ("country/FRA", "party"),
        ("DACTotal", "total"),
        ("G7", "total"),
        ("DACUnspecified", "residual"),
        ("country/XYZ", None),
    ]
    CUT_VERSION = "cv_" + "c" * 32

    def __init__(self, *, spec_id: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version_of(_parquet_bytes())
        self.artifacts = {cut: self._artifact(cut=cut) for cut in (False, True)}
        self.fetched: list[str] = []

    def _providers(self, *, cut: bool) -> list[tuple[str, str | None]]:
        return [(name, kind) for name, kind in self.PROVIDERS if not (cut and kind == "total")]

    def _artifact(self, *, cut: bool) -> bytes:
        providers = self._providers(cut=cut)
        count = len(providers)
        table = pa.table(
            {
                "stat_var": pa.array(["dcid:Test"] * count, type=pa.string()),
                "financingProvider": pa.array([name for name, _ in providers]),
                "financingRecipient": pa.array(["country/KEN"] * count),
                "time_period": pa.array(["2021"] * count, type=pa.string()),
                "value": pa.array([float(index + 1) for index in range(count)]),
                "financingProvider_party_kind": pa.array(
                    [kind for _, kind in providers], pa.string()
                ),
                "financingRecipient_party_kind": pa.array(["party"] * count),
            }
        )
        buf = io.BytesIO()
        pq.write_table(table, buf)
        return buf.getvalue()

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets"
        options = json.loads(request.content)["options"]
        cut = options.get("without_party_totals") is True
        providers = self._providers(cut=cut)
        response = _manifest_response(
            spec_id=self.spec_id, content_version=self.CUT_VERSION if cut else self.content_version
        )
        response["definition"]["identity"] = _identity_doc(**_FLOW_OPEN_PROVIDER)
        response["coverage"]["rows"] = len(providers)
        response["coverage"]["dimensions"] = [
            {"count": len(providers), "label": "financingProvider", "axis": "origin"},
            {"count": 1, "label": "financingRecipient", "axis": "destination"},
        ]
        if cut:
            response["trace"] = {
                "party_totals_left_out": [
                    {"role": "financingProvider", "entities": ["DACTotal", "G7"]}
                ]
            }
        response["artifacts"][0] |= {
            "artifact_digest": digest_of(self.artifacts[cut]),
            "rendering": _apis_rendering(options, response["coverage"]["dimensions"]),
        }
        return httpx2.Response(200, json=response)

    async def fetch(self, *, artifact_digest: str, **_: Any) -> bytes:
        self.fetched.append(artifact_digest)
        return next(data for data in self.artifacts.values() if digest_of(data) == artifact_digest)


class _MisshapenTotalsMint(_FlowMint):
    """`_FlowMint` whose cut lists its left-out totals as a mapping, not a list."""

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        response = super().handler(request)
        body = json.loads(response.content)
        body["trace"] = {"party_totals_left_out": {"financingProvider": ["G7"]}}
        return httpx2.Response(200, json=body)


async def test_a_mint_whose_left_out_totals_are_misshapen_refuses_without_their_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal counts the fields that did not match; pydantic's text, the values it
    read and its docs link stay out of the message and `fix`."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition(**_FLOW_OPEN_PROVIDER)
    upstream = _MisshapenTotalsMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    set_frame_store(InMemoryMaterialisationStore())

    (result,) = await _call_get_data_in_one_process(
        upstream.handler,
        _StubStore(stored),
        [{"spec_id": stored.spec_id, "without_party_totals": True}],
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    detail = result.structured_content["fix"]["detail"]
    assert detail == "1 field in the mint response did not match the shape this service expects"
    shown = json.dumps(result.structured_content) + "".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    for leaked in ("G7", "financingProvider", "pydantic", "input_value", "validation error"):
        assert leaked not in shown


async def test_a_frame_without_party_totals_is_dfo_apis_cut_version_held_and_served_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition(**_FLOW_OPEN_PROVIDER)
    upstream = _FlowMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    with_totals, left_out, left_out_again = await _call_get_data_in_one_process(
        upstream.handler,
        _StubStore(stored),
        [
            {"spec_id": stored.spec_id, "place_types": True},
            {"spec_id": stored.spec_id, "without_party_totals": True},
            {"spec_id": stored.spec_id, "without_party_totals": True},
        ],
    )

    assert [r.is_error for r in (with_totals, left_out, left_out_again)] == [False] * 3
    assert with_totals.structured_content is not None
    assert left_out.structured_content is not None
    assert left_out_again.structured_content is not None
    kept_ref = FrameRef.model_validate(with_totals.structured_content["frame_ref"])
    cut_ref = FrameRef.model_validate(left_out.structured_content["frame_ref"])
    # The manifest names apis' cut version, and the frame is held under the pair its
    # kinds and the cut derive from that version.
    assert left_out.structured_content["content_version"] == _FlowMint.CUT_VERSION
    assert cut_ref == frame_ref_for(
        spec_id=stored.spec_id,
        content_version=_FlowMint.CUT_VERSION,
        columns=KIND_COLUMNS,
        without_party_totals=True,
        artifact_digest=digest_of(upstream.artifacts[True]),
    )
    assert cut_ref != kept_ref
    # The repeat is a store hit: it fetches nothing and names the same frame.
    assert left_out_again.structured_content["frame_ref"] == cut_ref.model_dump()
    assert upstream.fetched == [
        digest_of(upstream.artifacts[False]),
        digest_of(upstream.artifacts[True]),
    ]
    kept_held = await frame_store.get(kept_ref)
    cut_held = await frame_store.get(cut_ref)
    assert kept_held is not None
    assert cut_held is not None
    assert sorted(kept_held[0].table.column("financingProvider").to_pylist()) == sorted(
        name for name, _ in upstream.PROVIDERS
    )
    assert sorted(cut_held[0].table.column("financingProvider").to_pylist()) == [
        "DACUnspecified",
        "country/FRA",
        "country/XYZ",
    ]
    # The record keeps the option, so a replay asks apis for the cut again.
    record = await frame_store.get_mint_record(cut_ref)
    assert record is not None
    assert record.dataset == FrameRef(spec_id=stored.spec_id, content_version=_FlowMint.CUT_VERSION)
    assert record.options == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "columns": list(KIND_COLUMNS),
        "without_party_totals": True,
    }
    # The digest names the totals the manifest's trace lists, on the fresh mint and the hit.
    for result in (left_out, left_out_again):
        assert "Left out of the frame: 2 group totals among providers (DACTotal and G7)" in text_of(
            result
        )
    assert "Left out of the frame" not in text_of(with_totals)


@pytest.mark.parametrize(
    "identity",
    [_FLOW_OPEN_PROVIDER, {"entities": {}}],
    ids=["open-provider", "no-bound-or-open-role"],
)
async def test_a_typed_flow_frame_is_named_by_the_enrichment_of_its_own_roles(
    monkeypatch: pytest.MonkeyPatch, identity: dict[str, Any]
) -> None:
    """The frame's role columns choose its columns, so a flow spec that
    binds and opens no role gets its parties' types and kinds, and a spec naming a flow
    axis keeps the pair it was named by when data-mcp listed those columns itself."""
    monkeypatch.undo()  # the real `materialise_and_register`
    stored = _stored_definition(**identity)
    upstream = _FlowMint(spec_id=stored.spec_id)
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)

    result = await _call_get_data(
        upstream.handler, _StubStore(stored), {"spec_id": stored.spec_id, "place_types": True}
    )

    assert result.is_error is False, result.structured_content
    assert result.structured_content is not None
    listed = ["financingProvider_type", "financingRecipient_type", *KIND_COLUMNS]
    named = FrameRef.model_validate(result.structured_content["frame_ref"])
    assert named == frame_ref_for(
        spec_id=stored.spec_id,
        content_version=upstream.content_version,
        columns=tuple(listed),
        artifact_digest=digest_of(upstream.artifacts[False]),
    )
    record = await frame_store.get_mint_record(named)
    assert record is not None
    assert record.options == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "columns": sorted(listed),
    }


# `GET /api/datasets/{id}/options` as apis answered it for the DAC2a spec "official
# development assistance to Kenya from every provider, 2015-2022": the definition, coverage
# and trace `_RegistryFlowMint`'s manifests carry.
_REGISTRY_OPTIONS = json.loads(
    (
        Path(__file__).parent.parent
        / "fixtures"
        / "get_data"
        / "options_dac2a_kenya_open_provider.json"
    ).read_text()
)
_REGISTRY_SPEC_ID = _REGISTRY_OPTIONS["definition"]["spec_id"]


class _RegistryFlowMint:
    """apis' mint for the spec `_REGISTRY_OPTIONS` records, which the definition store does
    not hold: a flow table that refuses a place type column and serves the artifact of the
    rendering that asks for party kinds, cut of the providers of kind `total` under a version
    of its own (`CUT_VERSION`) when the mint asks for `without_party_totals`. Every manifest
    carries the recorded definition, coverage and trace. Records each request."""

    CUT_VERSION = "cv_" + "d" * 32

    PROVIDERS: ClassVar[list[tuple[str, str | None]]] = [
        ("country/FRA", "party"),
        ("DACWorldBank", "total"),
        ("WorldBankGroup", "total"),
        ("AfricanDevelopmentBankGroup", "total"),
        ("country/XYZ", None),
    ]

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any] | None]] = []
        self.artifacts = {cut: self._artifact(cut=cut) for cut in (False, True)}
        self.fetched: list[str] = []
        # Set to serve a coverage that counts the years alone, though the frame holds both
        # party roles.
        self.coverage_without_roles = False

    def _artifact(self, *, cut: bool) -> bytes:
        """The frame of the rendering that asks for party kinds, less the providers of kind
        `total` when `cut`."""
        providers = [(name, kind) for name, kind in self.PROVIDERS if not (cut and kind == "total")]
        count = len(providers)
        buf = io.BytesIO()
        pq.write_table(
            pa.table(
                {
                    "stat_var": pa.array(["dcid:Test"] * count),
                    "financingProvider": pa.array([name for name, _ in providers]),
                    "financingRecipient": pa.array(["country/KEN"] * count),
                    "time_period": pa.array(["2021"] * count),
                    "value": pa.array([float(index + 1) for index in range(count)]),
                    "financingProvider_party_kind": pa.array(
                        [kind for _, kind in providers], pa.string()
                    ),
                    "financingRecipient_party_kind": pa.array(["party"] * count),
                }
            ),
            buf,
        )
        return buf.getvalue()

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets", request.url.path
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        columns = body["options"].get("columns")
        if columns == ["observationAbout_type"]:
            return _column_unknown(served=["financingProvider_type", "financingRecipient_type"])
        cut = body["options"].get("without_party_totals") is True
        response = _manifest_response(
            spec_id=body["input"]["spec_id"],
            content_version=self.CUT_VERSION if cut else _REGISTRY_OPTIONS["content_version"],
        )
        response["definition"] = _REGISTRY_OPTIONS["definition"]
        response["coverage"] = _REGISTRY_OPTIONS["coverage"]
        response["trace"] = _REGISTRY_OPTIONS["trace"]
        if cut:
            response["trace"] = response["trace"] | {
                "party_totals_left_out": [
                    {
                        "role": "financingProvider",
                        "entities": sorted(
                            name for name, kind in self.PROVIDERS if kind == "total"
                        ),
                    }
                ]
            }
        response["artifacts"][0] |= {
            "artifact_digest": digest_of(self.artifacts[cut]),
            "rendering": _apis_rendering(body["options"], response["coverage"]["dimensions"]),
        }
        if self.coverage_without_roles:
            dimensions = response["coverage"]["dimensions"]
            response["coverage"] = response["coverage"] | {
                "dimensions": [d for d in dimensions if d["label"] == "years"]
            }
        return httpx2.Response(200, json=response)

    async def fetch(self, *, artifact_digest: str, **_: Any) -> bytes:
        self.fetched.append(artifact_digest)
        return next(data for data in self.artifacts.values() if digest_of(data) == artifact_digest)


@pytest.mark.parametrize(
    ("argument", "columns", "totals_served"),
    [
        ("place_types", ("default", None), True),
        ("without_party_totals", (None, list(KIND_COLUMNS)), False),
    ],
)
async def test_a_flow_spec_the_definition_store_lacks_is_minted_with_kinds(
    monkeypatch: pytest.MonkeyPatch,
    argument: str,
    columns: tuple[str | None, list[str] | None],
    totals_served: bool,
) -> None:
    monkeypatch.undo()  # the real `materialise_and_register`
    upstream = _RegistryFlowMint()
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    frame_store = InMemoryMaterialisationStore()
    set_frame_store(frame_store)
    definitions = _RecordingStore()

    result = await _call_get_data(
        upstream.handler, definitions, {"spec_id": _REGISTRY_SPEC_ID, argument: True}
    )

    assert result.is_error is False, result.structured_content
    assert result.structured_content is not None
    # The mint asks for the kinds on the registry-fallback path, with no definition beside it,
    # and nothing is read before it or kept after it.
    assert [
        (path, (body["options"].get("enrichment"), body["options"].get("columns")))
        for path, body in upstream.requests
    ] == [("/api/datasets", columns)]
    mint = upstream.requests[0][1]
    assert mint is not None
    assert ("without_party_totals" in mint["options"]) is not totals_served
    assert "definition" not in mint["input"]
    assert definitions.put_calls == []
    held = await frame_store.get(FrameRef.model_validate(result.structured_content["frame_ref"]))
    assert held is not None
    table = held[0].table
    assert set(table.column("financingProvider_party_kind").to_pylist()) >= {"party"}
    providers = set(table.column("financingProvider").to_pylist())
    assert ("DACWorldBank" in providers) is totals_served
    assert ("country/XYZ" in providers) and ("country/FRA" in providers)


@pytest.mark.parametrize(
    ("argument", "coverage_without_roles"),
    [("place_types", False), ("without_party_totals", False), ("without_party_totals", True)],
    ids=["place_types", "without_party_totals", "coverage-without-roles"],
)
async def test_a_served_flow_frame_without_a_sides_kinds_is_refused(
    monkeypatch: pytest.MonkeyPatch, argument: str, coverage_without_roles: bool
) -> None:
    # apis lists the rendering the call asked for, and its frame holds the provider side
    # without that side's kinds, so a sum would count its group totals beside its parties.
    # The frame's own columns decide, whatever roles the manifest's coverage counts.
    # Nothing is stored or recorded, so the same call succeeds once apis serves the kinds.
    monkeypatch.undo()  # the real `materialise_and_register`
    upstream = _RegistryFlowMint()
    upstream.coverage_without_roles = coverage_without_roles
    served = upstream.artifacts
    upstream.artifacts = {
        cut: _without_column(data, "financingProvider_party_kind") for cut, data in served.items()
    }
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    frame_store = _RecordsKept()
    set_frame_store(frame_store)
    arguments = {"spec_id": _REGISTRY_SPEC_ID, argument: True}

    refused = await _call_get_data(upstream.handler, _RecordingStore(), arguments)

    assert refused.is_error is True
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "upstream_error"
    assert "frame_ref" not in refused.structured_content
    assert len(upstream.fetched) == 1
    assert await frame_store.list_frames() == []
    assert frame_store.records == []

    upstream.artifacts = served
    set_frame_store(frame_store)  # the first call's session closed the store it was given
    minted = await _call_get_data(upstream.handler, _RecordingStore(), arguments)

    assert minted.is_error is False, minted.structured_content
    assert minted.structured_content is not None
    ref = FrameRef.model_validate(minted.structured_content["frame_ref"])
    assert await frame_store.get(ref) is not None
    assert [record.frame for record in frame_store.records] == [ref]


@pytest.mark.parametrize("argument", ["place_types", "without_party_totals"])
async def test_a_held_flow_frame_without_a_sides_kinds_is_refused(
    monkeypatch: pytest.MonkeyPatch, argument: str
) -> None:
    # The store already holds the frame the call names, and it holds the provider side
    # without that side's kinds. The call refuses it as it would the same artifact fetched,
    # with no fetch and no record, whoever wrote it.
    monkeypatch.undo()  # the real `materialise_and_register`
    upstream = _RegistryFlowMint()
    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", upstream.fetch)
    arguments = {"spec_id": _REGISTRY_SPEC_ID, argument: True}
    probe = InMemoryMaterialisationStore()
    set_frame_store(probe)
    minted = await _call_get_data(upstream.handler, _RecordingStore(), arguments)
    assert minted.structured_content is not None
    ref = FrameRef.model_validate(minted.structured_content["frame_ref"])
    probed = await probe.get(ref)
    assert probed is not None
    served = next(
        data for data in upstream.artifacts.values() if digest_of(data) in upstream.fetched
    )
    frame_store = _RecordsKept()
    await frame_store.put(
        ref,
        frame=frame_from_parquet_bytes(_without_column(served, "financingProvider_party_kind")),
        trace=probed[1],
        writer="another writer",
    )
    set_frame_store(frame_store)
    upstream.fetched.clear()

    refused = await _call_get_data(upstream.handler, _RecordingStore(), arguments)

    assert refused.is_error is True
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "upstream_error"
    assert "frame_ref" not in refused.structured_content
    assert upstream.fetched == []
    assert frame_store.records == []


@pytest.mark.parametrize("degraded_reason", ["fetch", "store_unchecked"])
async def test_a_kinds_call_whose_frame_could_not_be_read_refuses_to_retry(
    monkeypatch: pytest.MonkeyPatch, degraded_reason: str
) -> None:
    # The artifact could not be fetched, and for `store_unchecked` the store did not say
    # whether it holds the frame either. The frame's columns were never read, so a call that
    # asked for the kinds hands back no reference a verb could read unchecked.
    monkeypatch.undo()  # the real `materialise_and_register`
    upstream = _RegistryFlowMint()

    async def unfetched(**_: Any) -> None:
        return None

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", unfetched)
    if degraded_reason == "store_unchecked":

        async def unchecked(*_: Any, **__: Any) -> str:
            return "store_unchecked"

        monkeypatch.setattr("data_mcp.frames.register._check_store", unchecked)
    set_frame_store(InMemoryMaterialisationStore())

    refused = await _call_get_data(
        upstream.handler,
        _RecordingStore(),
        {"spec_id": _REGISTRY_SPEC_ID, "without_party_totals": True},
    )

    assert refused.is_error is True
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "service_unavailable"
    assert refused.structured_content["retry_after_s"] is not None
    assert "frame_ref" not in refused.structured_content


@pytest.mark.parametrize(
    ("renamed", "dropped"),
    [
        ({}, "financingRecipient_party_kind"),
        ({"financingProvider": "creditor"}, "financingProvider_party_kind"),
    ],
    ids=["recipient-kinds-missing", "creditor-kinds-missing"],
)
async def test_a_replayed_kinds_root_whose_frame_lacks_a_sides_kinds_is_refused(
    monkeypatch: pytest.MonkeyPatch, renamed: dict[str, str], dropped: str
) -> None:
    # A recorded `without_party_totals` root is minted again with `KIND_COLUMNS`, and the
    # frame apis serves lacks one side's kind column: the recipient's, or a provider side
    # spelt `creditor` whose kind column is missing. Nothing is stored.
    monkeypatch.undo()  # the real `materialise_and_register`
    recorded = _EVERY_PARTY_MINTS["kinds"]
    manifest = recorded["manifest"]
    stored = StoredDefinition(
        spec_id=manifest["definition"]["spec_id"],
        schema_version=1,
        canonical_bytes=canonicalize(manifest["definition"]["identity"]),
    )
    table = pq.read_table(io.BytesIO(_EVERY_PARTY_KINDS_ARTIFACT)).drop_columns([dropped])
    table = table.rename_columns([renamed.get(name, name) for name in table.column_names])
    buf = io.BytesIO()
    pq.write_table(table, buf)
    artifact = buf.getvalue()

    async def fetch(*, artifact_digest: str, **_: Any) -> bytes:
        assert artifact_digest == digest_of(artifact)
        return artifact

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    frame_store = _RecordsKept()
    set_frame_store(frame_store)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        options = json.loads(request.content)["options"]
        sent.append(options)
        response = _recorded_every_party_mint(options)
        response["artifacts"][0]["artifact_digest"] = digest_of(artifact)
        return httpx2.Response(200, json=response)

    pair = FrameRef(spec_id=stored.spec_id, content_version=manifest["content_version"])
    record = MintRecord(frame=pair, dataset=pair, options=recorded["options"], scope={})

    refused = await _mint_recorded_root(handler, stored, record)

    # The recording sent the kinds unsorted; a replay sends them sorted.
    assert sent == [recorded["options"] | {"columns": sorted(recorded["options"]["columns"])}]
    assert isinstance(refused, ToolResult)
    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "upstream_error"
    assert await frame_store.list_frames() == []
    assert frame_store.records == []


@pytest.mark.parametrize("role", sorted(FLOW_PARTY_ROLE_COLUMNS))
def test_a_frame_holding_a_flow_party_role_without_its_kind_column_is_refused(
    role: str,
) -> None:
    refusal = kind_columns_refusal([role, "value"], frame="the frame")

    assert refusal is not None
    assert refusal.code == "upstream_error"
    assert kind_columns_refusal([role, f"{role}_party_kind"], frame="the frame") is None


class _RecordsKept(InMemoryMaterialisationStore):
    """An in-memory frame store that keeps every mint record put to it, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[MintRecord] = []

    @override
    async def put_mint_record(self, record: MintRecord) -> None:
        self.records.append(record)
        await super().put_mint_record(record)


def _without_column(data: bytes, column: str) -> bytes:
    """The parquet `data` without `column`."""
    table = pq.read_table(io.BytesIO(data))
    buf = io.BytesIO()
    pq.write_table(table.drop_columns([column]), buf)
    return buf.getvalue()


# Two mints dfo-apis dev served for the CRS health spec a "total across every provider and
# recipient" source compiles to: an identity that binds no entity and names no open role.
# `plain` is the mint sent without kinds, `kinds` the one sent with `KIND_COLUMNS` and the
# cut. Each trace's `resolved_stat_vars` is cut to its first two entries.
# `mint_crs_health_every_party_kinds.parquet` is the artifact dev served for `kinds`: 45
# rows, every provider and recipient with both sides' party cells.
_EVERY_PARTY_MINTS = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "get_data" / "mint_crs_health_every_party.json"
    ).read_text()
)
_EVERY_PARTY_KINDS_ARTIFACT = (
    Path(__file__).parent.parent
    / "fixtures"
    / "get_data"
    / "mint_crs_health_every_party_kinds.parquet"
).read_bytes()


def _recorded_every_party_mint(options: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded manifest of the mint whose options equal `options`, as dev answered it,
    `columns` compared as a set: the recording sent the kinds in another order."""

    def keyed(sent: Mapping[str, Any]) -> dict[str, Any]:
        return {**sent, "columns": sorted(sent.get("columns") or ())}

    served = next(
        mint for mint in _EVERY_PARTY_MINTS.values() if keyed(mint["options"]) == keyed(options)
    )
    return copy.deepcopy(served["manifest"])


@pytest.mark.parametrize(
    ("arguments", "kinds_served", "dropped"),
    [
        ({"stat_vars": "sum", "without_party_totals": True}, True, ()),
        (
            {"stat_vars": "sum", "without_party_totals": True},
            True,
            ("financingRecipient_party_kind",),
        ),
        (
            {"stat_vars": "sum", "place_types": True},
            False,
            ("financingProvider_party_kind", "financingRecipient_party_kind"),
        ),
    ],
    ids=["cut-asked", "cut-asked-recipient-kinds-missing", "types-asked-kinds-missing"],
)
async def test_a_spec_binding_no_flow_side_is_minted_with_the_kinds_its_frame_needs(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, Any],
    kinds_served: bool,
    dropped: tuple[str, ...],
) -> None:
    # The identity binds no entity, so its frame holds every provider and recipient, and a
    # call asking for kinds or the cut needs the kinds on both sides. A frame lacking either
    # side's kinds is refused and nothing is stored. `types-asked-kinds-missing` is apis
    # resolving the enrichment to no columns and serving a frame with no kinds.
    monkeypatch.undo()  # the real `materialise_and_register`
    kinds_mint = _EVERY_PARTY_MINTS["kinds"]["manifest"]
    identity = kinds_mint["definition"]["identity"]
    canonical_bytes = canonicalize(identity)
    stored = StoredDefinition(
        spec_id=kinds_mint["definition"]["spec_id"],
        schema_version=1,
        canonical_bytes=canonical_bytes,
    )
    assert spec_id_for(canonical_bytes) == stored.spec_id
    artifact = _EVERY_PARTY_KINDS_ARTIFACT
    for column in dropped:
        artifact = _without_column(artifact, column)

    async def fetch(*, artifact_digest: str, **_: Any) -> bytes:
        assert artifact_digest == digest_of(artifact)
        return artifact

    monkeypatch.setattr("data_mcp.frames.register.fetch_artifact_bytes", fetch)
    frame_store = _RecordsKept()
    set_frame_store(frame_store)
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(404, content=_problem_body(code="not_found", retryable=False))
        options = json.loads(request.content)["options"]
        sent.append(options)
        if options.get("enrichment") != "default":
            response = _recorded_every_party_mint(options)
        else:
            # An enrichment mint is the plain one, its rendering the columns apis resolved.
            response = _recorded_every_party_mint(_EVERY_PARTY_MINTS["plain"]["options"])
            rendering = _apis_rendering(options, response["coverage"]["dimensions"])
            if not kinds_served:
                rendering = {key: value for key, value in rendering.items() if key != "columns"}
            response["artifacts"][0]["rendering"] = rendering
        response["artifacts"][0]["artifact_digest"] = digest_of(artifact)
        return httpx2.Response(200, json=response)

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id, **arguments}
    )

    assert len(sent) == 1
    assert result.structured_content is not None
    if dropped:
        assert result.is_error is True
        assert result.structured_content["code"] == "upstream_error"
        assert await frame_store.list_frames() == []
        assert frame_store.records == []
        return
    assert result.is_error is False, result.structured_content
    assert set(KIND_COLUMNS) <= set(sent[0]["columns"])
    held = await frame_store.get(FrameRef.model_validate(result.structured_content["frame_ref"]))
    assert held is not None
    table = held[0].table
    for role in ("financingProvider", "financingRecipient"):
        assert "party" in set(table.column(f"{role}_party_kind").to_pylist())
    assert len(frame_store.records) == 1


def test_a_refusal_names_a_place_by_its_label_and_only_counts_one_without() -> None:
    """A model repeats a refusal's message to the user, so a place get_data holds no
    label for (one the spec's identity binds) is counted, never shown as its dcid."""
    labels = {"country/KEN": "Kenya"}
    assert get_data_mint._places_named(["country/KEN"], labels) == "Kenya"
    assert (
        get_data_mint._places_named(["country/KEN", "country/GHA"], labels)
        == "Kenya and 1 more place"
    )
    assert get_data_mint._places_named(["country/GHA", "country/NGA"], labels) == "2 places"


# Warning refs: every warning's refs labelled by one node lookup


# Two warnings naming three distinct refs between them, `country/KEN` in both, and one
# naming none.
_REF_WARNINGS: list[dict[str, Any]] = [
    {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": "2 of 14 series report at a different frequency.",
        "member_count": 14,
        "off_cadence_members": {"count": 2, "refs": ["dcid:country/KEN", "dcid:country/UGA"]},
    },
    {
        "code": "deflator_missing_omitted",
        "severity": "warn",
        "message": "It left out 2 entities.",
        "omitted_entity_years": {
            "count": 2,
            "entities": [
                {"ref": "dcid:country/KEN", "years": ["2004"]},
                {"ref": "dcid:country/TCD", "years": ["2010-2012"]},
            ],
        },
    },
    {"code": "facet_fallback", "severity": "info", "message": "Fell back."},
]


def _returned_warnings(result: CallToolResult) -> list[dict[str, Any]]:
    assert result.structured_content is not None
    return result.structured_content["warnings"]


def _with_messages(*messages: str) -> list[dict[str, Any]]:
    """`_REF_WARNINGS` with the given messages, in order, every field kept, and the two
    `stat_vars_summed` fields the stripped manifest dumps as null."""
    return [
        {"contributing_member_count": None, "stat_var_label": None, **warning, "message": message}
        for warning, message in zip(_REF_WARNINGS, messages, strict=True)
    ]


def _ref_warnings_handler(
    spec_id: str,
    nodes: Handler,
    node_requests: list[list[str]],
    *,
    on_mint: Callable[[], None] = lambda: None,
) -> Handler:
    """Answer the mint with `_REF_WARNINGS`, calling `on_mint` first, and the node batch
    route with `nodes`, recording each request's dcids in `node_requests`."""
    payload = _manifest_response(spec_id=spec_id)
    payload["warnings"] = _REF_WARNINGS

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            on_mint()
            return httpx2.Response(200, json=payload)
        if request.url.path == NODES_PATH:
            node_requests.append(json.loads(request.content)["dcids"])
            response = nodes(request)
            return response if isinstance(response, httpx2.Response) else await response
        raise AssertionError(f"unexpected call to {request.url.path}")

    return handler


async def _never_answers(_request: httpx2.Request) -> httpx2.Response:
    await asyncio.Event().wait()
    raise AssertionError("the wait above never ends")


def _labelled_nodes(request: httpx2.Request) -> httpx2.Response:
    """Kenya and Uganda by name; `country/TCD` not held."""
    country = load_node_fixture("node_country")
    labels = {"country/KEN": "Kenya", "country/UGA": "Uganda"}
    entries = [
        {**country, "ref": dcid, "label": labels[dcid]}
        if dcid in labels
        else {"ref": dcid, "status": "not_held"}
        for dcid in json.loads(request.content)["dcids"]
    ]
    return httpx2.Response(200, json={"nodes": entries})


async def test_every_warnings_refs_are_labelled_by_one_node_lookup() -> None:
    stored = _stored_definition()
    node_requests: list[list[str]] = []

    result = await _call_get_data(
        _ref_warnings_handler(stored.spec_id, _labelled_nodes, node_requests),
        _StubStore(stored),
        {"spec_id": stored.spec_id},
        routes_nodes=True,
    )

    assert result.is_error is False
    assert node_requests == [["country/KEN", "country/UGA", "country/TCD"]]
    text = text_of(result)
    assert "Series at another frequency: Kenya and Uganda." in text
    assert "Entities left out: Kenya (2004) and country/TCD (2010-2012)." in text
    # The harness copies the returned messages into card warnings.
    assert _returned_warnings(result) == _with_messages(
        "2 of 14 series report at a different frequency. "
        "Series at another frequency: Kenya and Uganda.",
        "It left out 2 entities. Entities left out: Kenya (2004) and country/TCD (2010-2012).",
        "Fell back.",
    )


async def test_a_mint_with_hundreds_of_long_warnings_succeeds_with_them_counted() -> None:
    """300 warnings of 2,500 characters, about 750 KB, which the returned manifest keeps
    whole. Printed in full in the digest as well, they would carry the result past
    `MAX_RESULT_BYTES` and the call would be refused as `over_ceiling`."""
    stored = _stored_definition()
    payload = _manifest_response(spec_id=stored.spec_id)
    payload["warnings"] = [
        {
            "code": ("date_coverage_partial", "slot_defaulted")[i % 2],
            "severity": "warn",
            "message": f"Warning {i}.".ljust(2_500, "x"),
        }
        for i in range(300)
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=payload)
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(handler, _StubStore(stored), {"spec_id": stored.spec_id})

    assert result.is_error is False
    sections = text_of(result).split("\n\n")
    shown = [section for section in sections if section.startswith("Warning ")]
    assert sum(len(section) for section in shown) <= NOTE_CHAR_BUDGET
    # Warnings 0 and 1 fit the character budget, one of each code.
    assert shown == [message.ljust(2_500, "x") for message in ("Warning 0.", "Warning 1.")]
    assert sections[-1] == "And 298 more warnings."
    assert len(_returned_warnings(result)) == 300


async def test_the_group_totals_left_out_of_the_frame_are_named_by_label() -> None:
    stored = _stored_definition()
    payload = _manifest_response(spec_id=stored.spec_id)
    payload["trace"] = {
        "party_totals_left_out": [{"role": "financingProvider", "entities": ["GroupOfSeven"]}]
    }
    node_requests: list[list[str]] = []

    def nodes(request: httpx2.Request) -> httpx2.Response:
        node_requests.append(json.loads(request.content)["dcids"])
        country = load_node_fixture("node_country")
        entries = [
            {**country, "ref": dcid, "label": "G7"}
            if dcid == "GroupOfSeven"
            else {"ref": dcid, "status": "not_held"}
            for dcid in node_requests[-1]
        ]
        return httpx2.Response(200, json={"nodes": entries})

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=payload)
        if request.url.path == NODES_PATH:
            return nodes(request)
        raise AssertionError(f"unexpected call to {request.url.path}")

    result = await _call_get_data(
        handler, _StubStore(stored), {"spec_id": stored.spec_id}, routes_nodes=True
    )

    assert result.is_error is False
    assert "GroupOfSeven" in node_requests[0]
    assert "Left out of the frame: 1 group total among providers (G7);" in text_of(result)


@pytest.mark.parametrize(
    ("nodes", "seconds_left"),
    [
        (
            lambda _request: httpx2.Response(
                500, content=_problem_body(code="internal", retryable=False)
            ),
            None,
        ),
        (lambda _request: httpx2.Response(200, json={"nodes": "not a list"}), None),
        # The mint answers with 3.05s of the call deadline left, so the label read, which
        # must leave 3s unspent, gets 0.05s: its request is sent and cut unanswered.
        (_never_answers, get_data_mint._STATISTICS_RESERVE_S + 0.05),
        # With the whole call deadline left, the read still stops at its own wait cap.
        (_never_answers, None),
    ],
    ids=["refused", "unparsable", "past_its_reserve", "past_its_wait_cap"],
)
async def test_a_failed_label_lookup_names_the_warnings_refs_bare(
    monkeypatch: pytest.MonkeyPatch, nodes: Handler, seconds_left: float | None
) -> None:
    # A short cap, so the hung route stops inside the guard below.
    monkeypatch.setattr(get_data_mint, "LABELS_READ_DEADLINE_S", 0.05)
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    stored = _stored_definition()
    node_requests: list[list[str]] = []

    def on_mint() -> None:
        if seconds_left is not None:
            clock.now = Settings().get_data_deadline_s - seconds_left

    # Without the read's own bound, the unanswered route would hold the call open; this
    # guard turns that into a failure instead of a hang.
    async with asyncio.timeout(5.0):
        result = await _call_get_data(
            _ref_warnings_handler(stored.spec_id, nodes, node_requests, on_mint=on_mint),
            _StubStore(stored),
            {"spec_id": stored.spec_id},
            routes_nodes=True,
        )

    assert result.is_error is False
    assert len(node_requests) == 1
    text = text_of(result)
    assert "Series at another frequency: country/KEN and country/UGA." in text
    assert "Entities left out: country/KEN (2004) and country/TCD (2010-2012)." in text
    assert _returned_warnings(result) == _with_messages(
        "2 of 14 series report at a different frequency. "
        "Series at another frequency: country/KEN and country/UGA.",
        "It left out 2 entities. "
        "Entities left out: country/KEN (2004) and country/TCD (2010-2012).",
        "Fell back.",
    )
