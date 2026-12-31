"""`common.materialisation.records.record_lookup`: a frame the store holds no mint record for
resolves through dfo-apis' rendering name route, read by `frame_mint_record` and
`frame_verdict`."""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_lookup, record_verdict
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import (
    MIN_LOOKUP_S,
    aclose_record_lookup,
    install_record_lookup,
    record_lookup_client,
    record_lookup_held,
    record_lookup_swapped,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    call_verdicts,
    frame_verdict,
    lookups_for_call,
)
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores.holder import RecordUndecodable, frame_mint_record, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.caller import CALLER_HEADER, CALLER_PRINCIPAL_HEADER, supplied_caller
from common.service.lifecycle import LIFECYCLE
from common.service.settings import Readers, readers
from testkit.identity_v2 import made
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset, dataset_created, problem_response, version_facts

_SPEC = "spec_" + "a" * 32
_DATASET = FrameRef(spec_id=_SPEC, content_version="cv_" + "d" * 32)
_DIGEST = "sha256:" + "1" * 64
_CALLER = "conversation:" + "c" * 32
# What proves whom a call to dfo-apis is counted against.
_PROOFS = (SERVICE_TOKEN_HEADER, CALLER_PRINCIPAL_HEADER, CALLER_HEADER)
_WHOLE = {
    "axis": "donor",
    "kind": "sum_of_members",
    "option": {"id": "donor:every", "label": "every donor"},
}
_STAMP = "5" * 64
_GROUPBY = {"by": ["time_period"], "op": "sum"}
_COLUMNS = ["party_kind", "party_class", "party_whole"]
# The rendering members a mint's name row holds, and the whole rendering the file the
# frame was read from is linked under.
_RENDERING: dict[str, Any] = {"columns": _COLUMNS, "groupby": _GROUPBY}
_FILE_RENDERING: dict[str, Any] = {
    "bundle": False,
    "format": "parquet",
    "layout": "frame",
    **_RENDERING,
}
_FRAME = frame_ref_for(
    spec_id=_SPEC,
    content_version=_DATASET.content_version,
    columns=tuple(_COLUMNS),
    groupby=_GROUPBY,
    enrichment_stamp=_STAMP,
    artifact_digest=_DIGEST,
)
# dfo-apis' answer for a current name, shaped as its versions door test
# (`test_a_rendering_name_answers_the_linked_file_s_whole_rendering_for_any_caller`).
_NAME = {
    "spec_id": _SPEC,
    "frame_version": _FRAME.content_version,
    "content_version": _DATASET.content_version,
    "rendering": _RENDERING,
    "artifact_digest": _DIGEST,
    "enrichment_stamp": _STAMP,
    "artifact_rendering": _FILE_RENDERING,
    "current": True,
    "created_at": "2026-12-01T10:00:00Z",
}
# Its answer for a version's own pair
# (`test_a_version_s_own_pair_answers_the_version_with_no_file`).
_LOGGER = logging.getLogger("caller")
_APIS_UNREAD = RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis")
_AS_GIVEN = RecordVerdict(verdict=Verdict.SEND_AS_GIVEN)


async def _verdict(ref: FrameRef = _FRAME, *, v2_enabled: bool = False) -> RecordVerdict:
    return await frame_verdict(
        ref.spec_id, ref.content_version, logger=_LOGGER, v2_enabled=v2_enabled
    )


def _named(**members: Any) -> httpx2.Response:
    return httpx2.Response(200, json={**_NAME, **members})


class _Apis:
    """dfo-apis' rendering name route, answering `name`, and its `/v2` version route,
    which `holder.frame_mint_record` asks first of a pair the store lacks
    (`record_lookup.served_version`), answering 404 `version_unknown` since no pair here is a
    `/v2` version. `paths` keeps the rendering name reads, `version_paths` the version reads."""

    def __init__(self, *, name: httpx2.Response | Exception | None = None) -> None:
        self.name = _named() if name is None else name
        self.paths: list[str] = []
        self.version_paths: list[str] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/datasets/"):
            self.version_paths.append(request.url.path)
            return problem_response("version_unknown")
        self.paths.append(request.url.path)
        if isinstance(self.name, Exception):
            raise self.name
        return self.name


@pytest.fixture
def store() -> Iterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


def _install(apis: _Apis) -> None:
    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(apis, apis="https://apis.test"),
            max_attempts=1,
        )
    )


@pytest.fixture(autouse=True)
def _no_lookup_left() -> Iterator[None]:
    yield
    set_record_lookup(None)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("version_withdrawn", RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, version=_FRAME)),
        ("version_expired", RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, version=_FRAME)),
        ("service_unavailable", _APIS_UNREAD),
    ],
)
@pytest.mark.parametrize("process_native", [False, True])
async def test_a_v2_version_problem_never_reaches_a_legacy_reader(
    store: InMemoryMaterialisationStore, code: str, expected: RecordVerdict, process_native: bool
) -> None:
    version_path = f"/v2/datasets/{_FRAME.spec_id}/versions/{_FRAME.content_version}"
    paths: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        assert request.url.path == version_path
        return problem_response(code)

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(reply, apis="https://apis.test"),
            max_attempts=1,
        )
    )

    readers.set(Readers(native=process_native))
    with lookups_for_call():
        assert await _verdict(v2_enabled=not process_native) == expected
        assert await _verdict(v2_enabled=True) == expected
    assert paths == [version_path]


async def test_v2_record_lookup_refuses_a_version_response_for_a_different_pair(
    store: InMemoryMaterialisationStore,
) -> None:
    asked = f"/v2/datasets/{_SPEC}/versions/{_FRAME.content_version}"
    paths: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        return httpx2.Response(200, json=version_facts(_SPEC, "cv_" + "f" * 32))

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(reply, apis="https://apis.test"),
            max_attempts=1,
        )
    )
    assert await _verdict(v2_enabled=True) == RecordVerdict(
        verdict=Verdict.UNDECODABLE, reason="version_unverified"
    )
    assert paths == [asked]


async def test_a_store_record_is_read_with_no_call(store: InMemoryMaterialisationStore) -> None:
    record = MintRecord(frame=_FRAME, dataset=_DATASET, options={"format": "parquet"})
    await store.put_mint_record(record)
    apis = _Apis()
    _install(apis)

    assert await frame_mint_record(_SPEC, _FRAME.content_version, logger=_LOGGER) == record
    assert apis.paths == []


async def test_with_no_lookup_installed_a_missing_record_stays_unknown(
    store: InMemoryMaterialisationStore,
) -> None:
    assert await _verdict() == _AS_GIVEN


async def test_a_call_with_too_little_time_left_asks_nothing(
    store: InMemoryMaterialisationStore,
) -> None:
    apis = _Apis()
    _install(apis)

    with use_call_deadline(CallDeadline.after(MIN_LOOKUP_S / 2)):
        assert await _verdict() == _APIS_UNREAD

    assert apis.paths == []


async def test_the_lookup_presents_the_live_refresh_principal_for_an_import_alone(
    monkeypatch: pytest.MonkeyPatch, store: InMemoryMaterialisationStore
) -> None:
    requests: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path == "/v2/datasets":
            return dataset_created(_SPEC, whole=_WHOLE)
        return httpx2.Response(200, json=dataset(_SPEC, definition=made()))

    transport = StubTransport(answer, apis="http://apis.test")
    monkeypatch.setattr(
        record_lookup, "LiveApisClient", functools.partial(LiveApisClient, transport=transport)
    )
    install_record_lookup(
        base_url="http://apis.test",
        names_frames=True,
        caller_principal="vouching",
        live_refresh_principal="live",
    )
    client = record_lookup_client()
    assert client is not None

    with supplied_caller(_CALLER):
        await client.import_dataset(definition={"version": 1})
        await client.post_dataset_whole(base=_SPEC, whole={"axis": "donor"})

    assert [request.headers.get("x-dfo-principal") for request in requests] == ["live", None]
    # Each is counted against the one it is made for.
    assert [request.headers.get(CALLER_HEADER) for request in requests] == [_CALLER, _CALLER]


async def test_the_lookup_closes_when_the_last_service_releases_it(
    store: InMemoryMaterialisationStore, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=record_lookup.__name__):
        install_record_lookup(base_url="http://apis.test", names_frames=True)
        install_record_lookup(base_url="http://apis.test", names_frames=True)
    client = record_lookup._installed.client
    assert client is not None
    assert caplog.records == []

    await aclose_record_lookup()
    assert record_lookup._installed.client is client
    await aclose_record_lookup()

    assert record_lookup._installed.client is None


@pytest.mark.parametrize("for_job", [True, False], ids=["job", "service"])
async def test_a_job_names_itself_and_waits_and_a_service_names_its_visitor(
    monkeypatch: pytest.MonkeyPatch, store: InMemoryMaterialisationStore, for_job: bool
) -> None:
    requests: list[httpx2.Request] = []
    waits: list[float] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if len(requests) == 1:
            return problem_response("rate_limited", retry_after=3)
        return dataset_created(_SPEC, whole=_WHOLE)

    async def token() -> dict[str, str]:
        return {TOKEN_HEADER: "Bearer header.payload.signature"}

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(
        record_lookup,
        "LiveApisClient",
        functools.partial(
            LiveApisClient,
            transport=StubTransport(answer, apis="http://apis.test"),
            sleep=sleep,
        ),
    )
    monkeypatch.setattr(record_lookup, "apis_auth_provider", lambda *, base_url: token)
    install_record_lookup(
        base_url="http://apis.test",
        names_frames=True,
        caller_principal=None if for_job else "vouching",
        for_job=for_job,
    )
    client = record_lookup_client()
    assert client is not None

    if for_job:
        await client.post_dataset_whole(base=_SPEC, whole={"axis": "donor"})
        assert waits[0] >= 3
    else:
        with pytest.raises(LiveApisError), supplied_caller(_CALLER):
            await client.post_dataset_whole(base=_SPEC, whole={"axis": "donor"})
        assert waits == []

    proof = {name: requests[-1].headers.get(name) for name in _PROOFS}
    assert proof == (
        {SERVICE_TOKEN_HEADER: "header.payload.signature"} | dict.fromkeys(_PROOFS[1:])
        if for_job
        else {
            SERVICE_TOKEN_HEADER: None,
            CALLER_PRINCIPAL_HEADER: "vouching",
            CALLER_HEADER: _CALLER,
        }
    )
    await aclose_record_lookup()


async def test_a_later_install_for_another_origin_shares_the_first_and_warns(
    store: InMemoryMaterialisationStore, caplog: pytest.LogCaptureFixture
) -> None:
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    client = record_lookup._installed.client

    with caplog.at_level(logging.WARNING, logger=record_lookup.__name__):
        install_record_lookup(base_url="http://other-apis.test", names_frames=True)

    assert record_lookup._installed.client is client
    assert [entry.levelno for entry in caplog.records] == [logging.WARNING]
    assert caplog.records[0].args == ("http://apis.test", "http://other-apis.test")
    await aclose_record_lookup()
    await aclose_record_lookup()


async def test_a_stored_record_that_does_not_decode_asks_dfo_apis_nothing(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record reads the same on every retry, so it is no store failure a retry mends,
    and the frame's rendering stays unknown."""

    async def undecodable(ref: FrameRef) -> MintRecord | None:
        raise FrameIntegrityError(ref, reason="sha256_mismatch")

    monkeypatch.setattr(store, "get_mint_record", undecodable)
    apis = _Apis()
    _install(apis)

    read = await frame_mint_record(_SPEC, _FRAME.content_version, logger=_LOGGER)

    assert read == RecordUndecodable(reason="sha256_mismatch")
    assert await _verdict() == RecordVerdict(verdict=Verdict.UNDECODABLE, reason="sha256_mismatch")
    assert apis.paths == []


async def test_a_reset_closes_the_client_whoever_holds_it() -> None:
    assert not record_lookup_held()
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    client = record_lookup._installed.client
    assert client is not None
    assert record_lookup_held()

    await reset_record_lookup()

    assert client.is_closed
    assert record_lookup._installed.client is None
    assert not record_lookup._installed.closed
    assert not record_lookup_held()


async def test_a_lookup_its_last_service_closed_is_still_held_until_reset() -> None:
    """The closed state answers `NameUnread`, so the suite's reset must clear it too."""
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    await aclose_record_lookup()

    assert record_lookup_held()
    await reset_record_lookup()
    assert not record_lookup_held()


async def test_concurrent_swaps_each_answer_their_own_task() -> None:
    """Two tasks each swap a client in; each reads through its own while both blocks are
    open, and the installed client stands after them."""
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    installed = record_lookup_client()
    both_in = asyncio.Barrier(2)

    async def swapped(name: str) -> tuple[bool, bool]:
        client = LiveApisClient(base_url=f"http://{name}.test", max_attempts=1)
        async with record_lookup_swapped(client):
            await both_in.wait()
            own = record_lookup_client() is client
            await both_in.wait()
            return own, record_lookup_client() is client

    assert await asyncio.gather(swapped("a"), swapped("b")) == [(True, True), (True, True)]
    assert record_lookup_client() is installed


async def test_leaving_the_call_cancels_a_read_no_reader_waits_on() -> None:
    """A reader that stopped waiting leaves its read running; the call's end cancels it."""
    started = asyncio.Event()

    async def slow(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx2.Response(200, json=_NAME)

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(slow, apis="https://apis.test"),
            max_attempts=1,
        )
    )
    set_store(InMemoryMaterialisationStore())
    try:
        with lookups_for_call():
            reader = asyncio.ensure_future(_verdict())
            await started.wait()
            reader.cancel()
            reads = call_verdicts.get()
            assert reads is not None
            [read] = reads.values()
        await asyncio.sleep(0)
        assert read.cancelled() or read.cancelling()
    finally:
        set_store(None)


async def test_the_shutdown_waits_for_a_read_the_call_cancelled_as_it_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read no reader waits on any longer is cancelled as the call ends. The process
    lifecycle keeps it, so its shutdown waits for the read to unwind before the clients
    it reads through close."""
    started = asyncio.Event()
    unwound: list[str] = []

    async def slow_read(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            for _ in range(3):
                await asyncio.sleep(0)
            unwound.append("read")

    monkeypatch.setattr(record_verdict, "frame_mint_record", slow_read)
    with lookups_for_call():
        reader = asyncio.ensure_future(_verdict())
        await started.wait()
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)

    await LIFECYCLE.close()

    assert unwound == ["read"]
