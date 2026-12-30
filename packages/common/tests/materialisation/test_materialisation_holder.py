"""`common.materialisation.stores.holder`: confirms it wires `Holder[MaterialisationStore]`
correctly -- not a re-test of `Holder` itself (see `test_holder.py` for that)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    FrameNotNamed,
    NameUnread,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.rendering import write_mint_record
from common.materialisation.stores.holder import (
    RecordUndecodable,
    StoreUnread,
    aclose_store,
    frame_mint_record,
    get_store,
    set_store,
)
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import LEGACY_TRACE_FORMAT, MaterialisationTrace
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response, version_facts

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
            base_url="http://apis.test",
            transport=StubTransport(lookup, apis="http://apis.test"),
            max_attempts=1,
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


@pytest.mark.parametrize(
    ("version", "expected", "paths"),
    [
        pytest.param(
            httpx2.Response(200, json=version_facts(_SPEC, _FRAME_CV)),
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [_V2_VERSION],
            id="served",
        ),
        pytest.param(
            problem_response("version_unknown"),
            RecordUndecodable(reason="version_unverified", exact_reference_needed=True),
            [_V2_VERSION],
            id="no-v2-version",
        ),
        pytest.param(
            problem_response("dataset_not_carried_over"),
            RecordUndecodable(reason="version_unverified"),
            [_V2_VERSION],
            id="uncarried-legacy-pair",
        ),
        pytest.param(
            problem_response("not_found"),
            RecordUndecodable(reason="version_unverified"),
            [_V2_VERSION],
            id="route-unavailable",
        ),
        *(
            pytest.param(
                problem_response(code),
                FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
                [_V2_VERSION],
                id=code,
            )
            for code in ("version_withdrawn", "version_replaced", "version_expired")
        ),
        pytest.param(
            httpx2.Response(308, headers={"Location": "/v2/datasets/x"}),
            RecordUndecodable(reason="version_unverified", exact_reference_needed=True),
            [_V2_VERSION],
            id="unchecked-redirect",
        ),
        pytest.param(
            problem_response("service_unavailable"),
            NameUnread(),
            [_V2_VERSION],
            id="unread",
        ),
    ],
)
async def test_a_pair_the_store_lacks_is_asked_of_the_v2_version_route_first(
    version: httpx2.Response, expected: object, paths: list[str]
) -> None:
    """With no stored proof of a v1 frame, the lookup never asks a version 1 route."""
    asked: list[str] = []

    def lookup(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        if request.url.path == _V2_VERSION:
            return version
        return httpx2.Response(404, json={"code": "snapshot_not_found", "retryable": False})

    set_store(InMemoryMaterialisationStore())
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(lookup, apis="http://apis.test"),
            max_attempts=1,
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
    return httpx2.Response(200, json=version_facts(_SPEC, _FRAME_CV))


def _naming_own_pair(request: httpx2.Request) -> httpx2.Response:
    """dfo-apis' renderings route naming `{_SPEC, _FRAME_CV}` as its version's own pair."""
    return httpx2.Response(
        200,
        json={
            "spec_id": _SPEC,
            "frame_version": _FRAME_CV,
            "content_version": _FRAME_CV,
            "rendering": {},
            "artifact_digest": None,
            "enrichment_stamp": None,
            "artifact_rendering": None,
            "current": True,
            "created_at": None,
        },
    )


@pytest.mark.parametrize(
    ("trace", "recorded", "lookup", "expected", "paths"),
    [
        pytest.param(_held_trace(), True, _unreachable, _RECORD, [], id="current-v1-frame"),
        pytest.param(
            _held_trace(),
            False,
            _naming_own_pair,
            MintRecord(
                frame=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
                dataset=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV),
                options=dict(DEFAULT_MINT_OPTIONS),
            ),
            [_RENDERINGS],
            id="current-v1-frame-unrecorded",
        ),
        pytest.param(
            _held_trace(v2=True),
            False,
            _unreachable,
            FrameNotNamed(version=FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)),
            [],
            id="current-v2-frame",
        ),
        pytest.param(
            _held_trace(legacy=True), True, _unreachable, _RECORD, [], id="legacy-frame-recorded"
        ),
        pytest.param(None, True, _unreachable, _RECORD, [], id="unheld-pair-recorded"),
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
    trace: MaterialisationTrace | None,
    recorded: bool,
    lookup: Callable[[httpx2.Request], httpx2.Response],
    expected: object,
    paths: list[str],
) -> None:
    """A stored mint record names a v1 pair and decides, whether or not the frame is
    held, with dfo-apis unreachable and asked nothing. Without one, a current-format
    trace is a `/v2` version or not by its mark alone, and a legacy-format trace cannot
    say, so dfo-apis' version route is asked. A current v1 frame with no record, as a
    failed record write leaves it, is named on the renderings route alone."""
    store = InMemoryMaterialisationStore()
    if recorded:
        await store.put_mint_record(_RECORD)

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return trace

    monkeypatch.setattr(store, "get_trace", get_trace)
    asked: list[str] = []

    def route(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return lookup(request)

    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(route, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        read = await frame_mint_record(_SPEC, _FRAME_CV, logger=logging.getLogger(__name__))
    finally:
        await reset_record_lookup()
        set_store(None)

    if lookup is _naming_own_pair:
        assert (read, asked) == (FrameNotNamed(legacy=True), [])
    else:
        assert (read, asked) == (expected, paths)


async def test_a_v1_trace_naming_another_frame_cannot_select_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryMaterialisationStore()

    async def get_trace(ref: FrameRef) -> MaterialisationTrace:
        return replace(_held_trace(), content_version=_VERSION_CV)

    monkeypatch.setattr(store, "get_trace", get_trace)
    monkeypatch.setattr("common.materialisation.stores.holder.get_store", lambda: store)
    read = await frame_mint_record(_SPEC, _FRAME_CV, logger=logging.getLogger(__name__))
    assert read == RecordUndecodable(reason="version_unverified")


_RENDERED_CV = "cv_" + "4" * 32
_DATASET = FrameRef(spec_id=_SPEC, content_version=_FRAME_CV)
# One record of each kind a caller writes, each over the dataset pair `_DATASET`: a bare
# read's default rendering (`rendering.record_bare_read`), a Spec root a runner recipe
# read (analysis-mcp `record_spec_reads`), and a lost record a refresh moved
# (presentation-mcp `_record_moved_pair`), which keeps no stamp, digest or count.
_CALLER_RECORDS = {
    "bare-read": MintRecord(frame=_DATASET, dataset=_DATASET, options=dict(DEFAULT_MINT_OPTIONS)),
    "spec-read": MintRecord(
        frame=FrameRef(spec_id=_SPEC, content_version=_RENDERED_CV),
        dataset=_DATASET,
        options={**DEFAULT_MINT_OPTIONS, "columns": ["party_kind"]},
        stat_var_count=3,
    ),
    "moved-pair": MintRecord(
        frame=frame_ref_for(
            spec_id=_SPEC,
            content_version=_FRAME_CV,
            columns=(),
            groupby={"by": ["time_period"], "op": "sum"},
            without_party_totals=True,
        ),
        dataset=_DATASET,
        options={"groupby": {"by": ["time_period"], "op": "sum"}, "without_party_totals": True},
    ),
}


@pytest.mark.parametrize("caller", list(_CALLER_RECORDS))
@pytest.mark.parametrize(
    ("version", "written"),
    [
        pytest.param(httpx2.Response(200, json=version_facts(_SPEC, _FRAME_CV)), False, id="v2"),
        pytest.param(problem_response("version_unknown"), True, id="v1"),
        pytest.param(problem_response("version_expired"), False, id="expired-v2"),
        pytest.param(problem_response("not_found"), False, id="route-missing"),
        pytest.param(
            httpx2.Response(308, headers={"Location": "/v2/datasets/x"}), False, id="moved"
        ),
        pytest.param(
            httpx2.Response(200, json=version_facts(_SPEC, "cv_" + "9" * 32)),
            False,
            id="another-version-named",
        ),
        pytest.param(problem_response("service_unavailable"), False, id="unread"),
    ],
)
async def test_a_mint_record_is_written_only_over_a_dataset_pair_that_is_no_v2_version(
    caller: str, version: httpx2.Response, written: bool
) -> None:
    """`write_mint_record` writes a record only when dfo-apis says its dataset pair is no
    `/v2` version, for every caller's record, which keeps every stored record a v1
    pair's (`frame_mint_record`). The dataset pair decides, never the frame's."""
    record = _CALLER_RECORDS[caller]
    asked: list[str] = []

    def route(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        if request.url.path == _V2_VERSION:
            return version
        return problem_response("not_found")

    store = InMemoryMaterialisationStore()
    set_store(store)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(route, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        took = await write_mint_record(record, logger=logging.getLogger(__name__))
    finally:
        await reset_record_lookup()
        set_store(None)

    stored = await store.get_mint_record(record.frame)
    assert (took, stored, asked) == (written, record if written else None, [_V2_VERSION])
