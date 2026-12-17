"""`common.materialisation.stores.holder`: confirms it wires `Holder[MaterialisationStore]`
correctly -- not a re-test of `Holder` itself (see `test_holder.py` for that)."""

from __future__ import annotations

import logging
from collections.abc import Callable

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NameUnread,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.stores.holder import (
    StoreUnread,
    aclose_store,
    frame_mint_record,
    get_store,
    set_store,
)
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import LEGACY_TRACE_FORMAT, MaterialisationTrace

_SPEC = "spec_" + "1" * 32
_FRAME_CV = "cv_" + "2" * 32
_VERSION_CV = "cv_" + "3" * 32


async def test_get_store_with_nothing_set_lazily_builds_an_in_memory_store() -> None:
    store = get_store()

    assert isinstance(store, InMemoryMaterialisationStore)
    assert get_store() is store


async def test_aclose_store_closes_the_set_store_and_clears_the_holder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = InMemoryMaterialisationStore()
    set_store(fake)

    with caplog.at_level(logging.INFO, logger="common.materialisation.stores.holder"):
        await aclose_store()

    assert [
        (entry.levelno, entry.args)
        for entry in caplog.records
        if entry.name == "common.materialisation.stores.holder"
    ] == [(logging.INFO, ("InMemoryMaterialisationStore",))]

    rebuilt = get_store()
    assert rebuilt is not fake
    assert isinstance(rebuilt, InMemoryMaterialisationStore)


async def test_aclose_store_twice_in_a_row_is_a_no_op(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="common.materialisation.stores.holder"):
        await aclose_store()
        await aclose_store()

    assert not [
        entry for entry in caplog.records if entry.name == "common.materialisation.stores.holder"
    ]


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        (
            MaterialisationTrace(
                upstream_trace={},
                spec_id=_SPEC,
                content_version=_FRAME_CV,
                dataset_content_version=_VERSION_CV,
                v2_version=True,
            ),
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_VERSION_CV)),
        ),
        (OSError("storage unreachable"), StoreUnread()),
    ],
    ids=["v2-version", "store-unread"],
)
async def test_a_frame_read_from_a_v2_version_is_never_looked_up_on_the_version_1_route(
    monkeypatch: pytest.MonkeyPatch, trace: MaterialisationTrace | Exception, expected: object
) -> None:
    """A frame the store holds with no mint record under a trace naming a `/v2` version
    has no record dfo-apis' version 1 renderings route names, so `frame_mint_record`
    answers `FrameNotNamed` without asking it, and a failed read of the frame
    `StoreUnread`."""
    store = InMemoryMaterialisationStore()

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        if isinstance(trace, Exception):
            raise trace
        return trace

    monkeypatch.setattr(store, "get_trace", get_trace)
    asked: list[httpx2.Request] = []

    def lookup(request: httpx2.Request) -> httpx2.Response:
        asked.append(request)
        return httpx2.Response(404, json={"code": "snapshot_not_found", "retryable": False})

    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(lookup), max_attempts=1
        )
    )
    try:
        read = await frame_mint_record(_SPEC, _FRAME_CV, logger=logging.getLogger(__name__))
    finally:
        await reset_record_lookup()
        set_store(None)

    assert (read, asked) == (expected, [])


_V2_VERSION = f"/v2/datasets/{_SPEC}/versions/{_FRAME_CV}"
_RENDERINGS = f"/api/datasets/{_SPEC}/renderings/{_FRAME_CV}"


_RECORD = MintRecord(
    frame=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
    dataset=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
    options={},
)


def _v2_problem(status: int, code: str, action: str) -> httpx2.Response:
    return httpx2.Response(status, json={"code": code, "action": action, "status": status})


@pytest.mark.parametrize(
    ("version", "expected", "paths", "stored"),
    [
        pytest.param(
            httpx2.Response(200, json={"id": _FRAME_CV, "dataset": _SPEC}),
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [_V2_VERSION],
            False,
            id="served",
        ),
        pytest.param(
            _v2_problem(404, "not_found", "stop"),
            FrameNotNamed(),
            [_V2_VERSION, _RENDERINGS],
            False,
            id="no-v2-version",
        ),
        pytest.param(
            httpx2.Response(308, headers={"Location": "/v2/datasets/x"}),
            FrameNotNamed(),
            [_V2_VERSION, _RENDERINGS],
            False,
            id="pinned-v1-pair",
        ),
        pytest.param(
            _v2_problem(503, "service_unavailable", "retry"),
            NameUnread(),
            [_V2_VERSION],
            False,
            id="unread",
        ),
        pytest.param(
            httpx2.Response(200, json={"id": _FRAME_CV, "dataset": _SPEC}),
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [_V2_VERSION],
            True,
            id="served-over-a-stored-record",
        ),
        pytest.param(
            _v2_problem(404, "not_found", "stop"),
            _RECORD,
            [_V2_VERSION],
            True,
            id="stored-record",
        ),
    ],
)
async def test_a_pair_the_store_lacks_is_asked_of_the_v2_version_route_first(
    version: httpx2.Response, expected: object, paths: list[str], stored: bool
) -> None:
    """A `spec_` pair is read on the `/v2` version route before the store's mint record
    and the version 1 renderings route, so a `/v2` version's pair reaches neither, even
    under a record written before it was known as one."""
    asked: list[str] = []

    def lookup(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        if request.url.path == _V2_VERSION:
            return version
        return httpx2.Response(404, json={"code": "snapshot_not_found", "retryable": False})

    store = InMemoryMaterialisationStore()
    if stored:
        await store.put_mint_record(_RECORD)
    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(lookup), max_attempts=1
        )
    )
    try:
        read = await frame_mint_record(_SPEC, _FRAME_CV, logger=logging.getLogger(__name__))
    finally:
        await reset_record_lookup()
        set_store(None)

    assert (read, asked) == (expected, paths)


def _held_trace(*, v2: bool = False, legacy: bool = False) -> MaterialisationTrace:
    """The trace of the frame `{_SPEC, _FRAME_CV}`, read from that pair's dataset."""
    if legacy:
        return MaterialisationTrace(
            upstream_trace={},
            spec_id=_SPEC,
            content_version=_FRAME_CV,
            dataset_content_version=_FRAME_CV,
            format_version=LEGACY_TRACE_FORMAT,
        )
    return MaterialisationTrace(
        upstream_trace={},
        spec_id=_SPEC,
        content_version=_FRAME_CV,
        dataset_content_version=_FRAME_CV,
        v2_version=v2,
    )


def _unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _serving(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"id": _FRAME_CV, "dataset": _SPEC})


@pytest.mark.parametrize(
    ("trace", "recorded", "lookup", "expected", "paths"),
    [
        pytest.param(_held_trace(), True, _unreachable, _RECORD, [], id="current-v1-frame"),
        pytest.param(
            _held_trace(v2=True),
            True,
            _unreachable,
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [],
            id="current-v2-frame",
        ),
        pytest.param(
            _held_trace(legacy=True), True, _unreachable, _RECORD, [], id="legacy-frame-recorded"
        ),
        pytest.param(
            _held_trace(legacy=True),
            False,
            _serving,
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [_V2_VERSION],
            id="legacy-frame-unrecorded",
        ),
    ],
)
async def test_a_current_trace_says_whether_its_frame_is_a_v2_version_without_dfo_apis(
    monkeypatch: pytest.MonkeyPatch,
    trace: MaterialisationTrace,
    recorded: bool,
    lookup: Callable[[httpx2.Request], httpx2.Response],
    expected: object,
    paths: list[str],
) -> None:
    """A frame held under a current-format trace is a `/v2` version or not by its mark,
    so it is read with dfo-apis unreachable and asks it nothing. A legacy-format frame's
    stored record is a v1 mint's and decides alike; with no record its trace cannot
    say, so dfo-apis' version route is asked."""
    store = InMemoryMaterialisationStore()
    if recorded:
        await store.put_mint_record(_RECORD)

    async def get_trace(ref: FrameRef) -> MaterialisationTrace:
        return trace

    monkeypatch.setattr(store, "get_trace", get_trace)
    asked: list[str] = []

    def route(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return lookup(request)

    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(route), max_attempts=1
        )
    )
    try:
        read = await frame_mint_record(_SPEC, _FRAME_CV, logger=logging.getLogger(__name__))
    finally:
        await reset_record_lookup()
        set_store(None)

    assert (read, asked) == (expected, paths)
