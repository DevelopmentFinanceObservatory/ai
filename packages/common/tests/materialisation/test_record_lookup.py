"""`common.materialisation.records.record_lookup`: a frame the store holds no mint record for
resolves through dfo-apis' rendering name route, read by `frame_mint_record` and
`frame_verdict`."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from common.apis.auth import ApisAuthError
from common.apis.client import LiveApisClient
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_lookup, record_verdict
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    MIN_LOOKUP_S,
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NameOutsideContract,
    NameUnread,
    aclose_record_lookup,
    install_record_lookup,
    named_record,
    record_lookup_client,
    record_lookup_held,
    record_lookup_swapped,
    reset_record_lookup,
    served_version,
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
from common.service.lifecycle import LIFECYCLE
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response, version_facts

_SPEC = "spec_" + "a" * 32
_DATASET = FrameRef(spec_id=_SPEC, content_version="cv_" + "d" * 32)
_DIGEST = "sha256:" + "1" * 64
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
_OWN_PAIR = {
    "spec_id": _SPEC,
    "frame_version": _DATASET.content_version,
    "content_version": _DATASET.content_version,
    "rendering": {},
    "artifact_digest": None,
    "enrichment_stamp": None,
    "artifact_rendering": None,
    "current": True,
    "created_at": None,
}
_LOGGER = logging.getLogger("caller")
_APIS_UNREAD = RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis")
_AS_GIVEN = RecordVerdict(verdict=Verdict.SEND_AS_GIVEN)
_GONE = RecordVerdict(verdict=Verdict.GONE)
_REVOKED = RecordVerdict(verdict=Verdict.REVOKED)


async def _verdict(ref: FrameRef = _FRAME, *, v2_enabled: bool = False) -> RecordVerdict:
    return await frame_verdict(
        ref.spec_id, ref.content_version, logger=_LOGGER, v2_enabled=v2_enabled
    )


def _problem(status: int, code: str, *, retryable: bool = False) -> httpx2.Response:
    return httpx2.Response(
        status, json={"code": code, "retryable": retryable, "detail": code, "status": status}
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


async def test_a_frame_the_store_lacks_resolves_through_its_rendering_name(
    store: InMemoryMaterialisationStore,
) -> None:
    apis = _Apis()
    _install(apis)

    answer = (await _verdict()).stated

    assert answer is not None
    assert answer.record.dataset == _DATASET
    assert answer.record.options == _FILE_RENDERING
    assert answer.rendering == {
        "without_party_totals": False,
        "columns": sorted(_COLUMNS),
        "groupby": _GROUPBY,
    }
    assert apis.paths == [f"/api/datasets/{_SPEC}/renderings/{_FRAME.content_version}"]
    # Nothing is kept: the next read asks dfo-apis again.
    assert await store.get_mint_record(_FRAME) is None
    assert await frame_mint_record(_SPEC, _FRAME.content_version, logger=_LOGGER) == answer.record
    assert len(apis.paths) == 2


async def test_an_incomplete_twin_s_file_resolves_without_its_marker(
    store: InMemoryMaterialisationStore,
) -> None:
    """A file whose graph metadata read failed is linked under its rendering with a
    `metadata` marker, which `get_data` leaves out of the options it records."""
    _install(_Apis(name=_named(artifact_rendering={**_FILE_RENDERING, "metadata": "incomplete"})))

    record = await named_record(_FRAME, logger=_LOGGER)

    assert isinstance(record, MintRecord)
    assert record.options == _FILE_RENDERING


async def test_a_version_s_own_pair_resolves_to_the_default_read(
    store: InMemoryMaterialisationStore,
) -> None:
    _install(_Apis(name=httpx2.Response(200, json=_OWN_PAIR)))

    answer = (await _verdict(_DATASET)).stated

    assert answer is not None
    assert answer.record == MintRecord(
        frame=_DATASET, dataset=_DATASET, options=dict(DEFAULT_MINT_OPTIONS)
    )
    assert answer.default_rows


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("version_withdrawn", RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, version=_FRAME)),
        ("version_expired", RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, version=_FRAME)),
        ("service_unavailable", _APIS_UNREAD),
    ],
)
async def test_a_v2_version_problem_never_reaches_a_legacy_reader(
    store: InMemoryMaterialisationStore, code: str, expected: RecordVerdict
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

    assert await _verdict(v2_enabled=True) == expected
    assert paths == [version_path]


@pytest.mark.parametrize("problem", ["not_found", "forbidden", "malformed"])
async def test_a_permanent_version_failure_only_goes_to_legacy_on_rollback(
    store: InMemoryMaterialisationStore,
    problem: str,
) -> None:
    version_path = f"/v2/datasets/{_SPEC}/versions/{_FRAME.content_version}"
    name_path = f"/api/datasets/{_SPEC}/renderings/{_FRAME.content_version}"
    paths: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if request.url.path == name_path:
            return _named()
        assert request.url.path == version_path
        if problem == "not_found":
            return problem_response("not_found")
        if problem == "forbidden":
            return off_contract(
                httpx2.Response(403), reason="the gateway refused the service credentials"
            )
        return off_contract(
            httpx2.Response(200, json={"id": _FRAME.content_version}),
            reason="missing version identity",
        )

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(reply, apis="https://apis.test"),
            max_attempts=1,
        )
    )
    with lookups_for_call():
        rollback = await _verdict()
        guarded = await _verdict(v2_enabled=True)
    assert rollback.verdict is Verdict.READ
    assert rollback.record is not None
    assert guarded == RecordVerdict(verdict=Verdict.UNDECODABLE, reason="version_unverified")
    assert paths == [version_path, name_path, version_path]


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


@pytest.mark.parametrize(
    ("apis", "named", "answer"),
    [
        (_Apis(name=_problem(404, "snapshot_not_found")), FrameNotNamed(), _AS_GIVEN),
        (_Apis(name=_problem(410, "artifact_expired")), FrameGone(), _GONE),
        (_Apis(name=_problem(410, "snapshot_revoked")), FrameRevoked(), _REVOKED),
        (_Apis(name=_problem(404, "spec_not_found")), FrameNotNamed(), _AS_GIVEN),
        (_Apis(name=_problem(500, "identity_quarantined")), NameUnread(), _APIS_UNREAD),
        (_Apis(name=_problem(422, "rendering_shape_unknown")), FrameNotNamed(), _AS_GIVEN),
        (_Apis(name=_named(current=None)), NameOutsideContract(), _AS_GIVEN),
        (
            _Apis(name=httpx2.Response(200, json={"spec_id": _SPEC})),
            NameOutsideContract(),
            _AS_GIVEN,
        ),
        (_Apis(name=httpx2.ConnectError("refused")), NameUnread(), _APIS_UNREAD),
        (
            _Apis(name=_problem(503, "service_unavailable", retryable=True)),
            NameUnread(),
            _APIS_UNREAD,
        ),
        (_Apis(name=httpx2.DecodingError("bad gzip")), NameOutsideContract(), _AS_GIVEN),
        (_Apis(name=httpx2.TooManyRedirects("loop")), NameOutsideContract(), _AS_GIVEN),
        (_Apis(name=_problem(403, "forbidden")), NameOutsideContract(), _AS_GIVEN),
        (_Apis(name=_problem(401, "unauthenticated")), NameUnread(), _APIS_UNREAD),
        (_Apis(name=httpx2.Response(404, text="no such host")), NameOutsideContract(), _AS_GIVEN),
        (_Apis(name=httpx2.Response(502, text="bad gateway")), NameUnread(), _APIS_UNREAD),
        (_Apis(name=httpx2.Response(408, text="timed out")), NameUnread(), _APIS_UNREAD),
        (_Apis(name=httpx2.Response(425, text="too early")), NameOutsideContract(), _AS_GIVEN),
        (_Apis(name=httpx2.Response(429, text="slow down")), NameUnread(), _APIS_UNREAD),
        (
            _Apis(name=_named(artifact_rendering={**_FILE_RENDERING, "columns": "party_kind"})),
            NameOutsideContract(),
            _AS_GIVEN,
        ),
        (
            _Apis(name=_named(artifact_rendering={**_FILE_RENDERING, "groupby": ["year"]})),
            NameOutsideContract(),
            _AS_GIVEN,
        ),
        (
            _Apis(name=_named(content_version="not-a-version")),
            NameOutsideContract(),
            _AS_GIVEN,
        ),
    ],
    ids=[
        "not-named",
        "file-gone",
        "revoked",
        "spec-not-registered",
        "identity-quarantined",
        "unknown-code",
        "not-stated-current",
        "name-outside-contract",
        "unreachable",
        "busy",
        "undecodable-body",
        "redirect-loop",
        "credentials-refused",
        "unauthenticated",
        "no-problem-code",
        "gateway-failed",
        "request-timeout",
        "too-early",
        "rate-limited",
        "columns-not-a-list",
        "groupby-not-a-mapping",
        "version-malformed",
    ],
)
async def test_a_frame_dfo_apis_cannot_name_reads_as_its_answer_says(
    store: InMemoryMaterialisationStore, apis: _Apis, named: object, answer: object
) -> None:
    _install(apis)

    assert await named_record(_FRAME, logger=_LOGGER) == named
    assert await _verdict() == answer
    assert await frame_mint_record(_SPEC, _FRAME.content_version, logger=_LOGGER) == named
    assert await store.get_mint_record(_FRAME) is None


@pytest.mark.parametrize(
    "name",
    [
        # A file rendering whose members do not hash to the pair asked for.
        _named(artifact_rendering={**_FILE_RENDERING, "columns": ["party_kind"]}),
        # A pair named by another file than the one dfo-apis states.
        _named(artifact_digest="sha256:" + "2" * 64),
        # A name with no file that is not the version's own pair.
        _named(artifact_rendering=None),
    ],
    ids=["file-names-another-frame", "another-file", "no-file"],
)
async def test_a_name_whose_file_does_not_name_the_frame_is_refused(
    store: InMemoryMaterialisationStore, name: httpx2.Response
) -> None:
    _install(_Apis(name=name))

    assert await named_record(_FRAME, logger=_LOGGER) == FrameNotNamed()
    assert await store.get_mint_record(_FRAME) is None


async def test_a_lookup_that_raises_sends_the_pair_as_given_and_logs_the_fault(
    store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A fault in the lookup's own code reads the same on every retry, so the pair goes
    on as given, with the exception logged as an error."""

    async def broken(**_: object) -> None:
        raise KeyError("lookup fault")

    _install(_Apis())
    client = record_lookup._installed.client
    assert client is not None
    monkeypatch.setattr(client, "read_rendering_name", broken)

    with caplog.at_level(logging.ERROR, logger="caller"):
        assert await named_record(_FRAME, logger=_LOGGER) == NameOutsideContract()
        assert await _verdict() == _AS_GIVEN
        assert (
            await frame_mint_record(_SPEC, _FRAME.content_version, logger=_LOGGER)
            == NameOutsideContract()
        )

    logged = [entry for entry in caplog.records if entry.name == "caller"]
    assert [entry.levelno for entry in logged] == [logging.ERROR] * 3
    assert all(isinstance(entry.exc_info and entry.exc_info[1], KeyError) for entry in logged)


_GATEWAY = httpx2.Request("GET", "https://apis.test")


@pytest.mark.parametrize(
    "fault",
    [
        httpx2.ReadError("reset"),
        httpx2.HTTPStatusError(
            "bad gateway", request=_GATEWAY, response=httpx2.Response(502, request=_GATEWAY)
        ),
        ApisAuthError("no token"),
    ],
    ids=["transport", "http-status", "auth"],
)
async def test_an_http_or_auth_fault_below_the_client_reads_as_unread(
    store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: Exception,
) -> None:
    """An exception the HTTP or auth layer raises past the client's own mapping is a
    failure a retry may mend, logged as a warning."""

    async def failing(**_: object) -> None:
        raise fault

    _install(_Apis())
    client = record_lookup._installed.client
    assert client is not None
    monkeypatch.setattr(client, "read_rendering_name", failing)

    with caplog.at_level(logging.WARNING, logger="caller"):
        assert await named_record(_FRAME, logger=_LOGGER) == NameUnread()
        assert await _verdict() == _APIS_UNREAD

    assert [entry.levelno for entry in caplog.records if entry.name == "caller"] == [
        logging.WARNING
    ] * 2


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


@pytest.mark.parametrize(
    ("name", "named"),
    [
        (_problem(401, "unauthenticated"), NameUnread()),
        (_problem(403, "forbidden"), NameOutsideContract()),
        (httpx2.Response(404, text="no such host"), NameOutsideContract()),
        (_named(current=None), NameOutsideContract()),
        (_problem(500, "identity_quarantined"), NameUnread()),
        (
            _named(artifact_rendering={**_FILE_RENDERING, "columns": "party_kind"}),
            NameOutsideContract(),
        ),
    ],
    ids=[
        "token-refused",
        "credentials-refused",
        "no-problem-code",
        "outside-contract",
        "identity-quarantined",
        "rendering-outside-contract",
    ],
)
async def test_a_refusal_naming_no_frame_is_logged_as_an_error(
    store: InMemoryMaterialisationStore,
    name: httpx2.Response,
    named: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install(_Apis(name=name))

    with caplog.at_level(logging.WARNING, logger="caller"):
        assert await named_record(_FRAME, logger=_LOGGER) == named

    assert [entry.levelno for entry in caplog.records if entry.name == "caller"] == [logging.ERROR]


async def test_a_call_with_too_little_time_left_asks_nothing(
    store: InMemoryMaterialisationStore,
) -> None:
    apis = _Apis()
    _install(apis)

    with use_call_deadline(CallDeadline.after(MIN_LOOKUP_S / 2)):
        assert await _verdict() == _APIS_UNREAD

    assert apis.paths == []


async def test_a_lookup_ends_with_the_calls_deadline(store: InMemoryMaterialisationStore) -> None:
    """Sleeps for the deadline below (0.6 s) to show the lookup stops at it."""

    async def slow(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        return httpx2.Response(200, json=_NAME)

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(slow, apis="https://apis.test"),
            max_attempts=1,
        )
    )
    started = time.monotonic()

    with use_call_deadline(CallDeadline.after(0.6)):
        assert await named_record(_FRAME, logger=_LOGGER) == NameUnread()

    assert time.monotonic() - started < 2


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


async def test_a_lookup_after_the_process_closed_it_reads_as_unread(
    store: InMemoryMaterialisationStore,
) -> None:
    """A call still running while the process shuts down cannot tell that no frame is
    named, so a retry against a running process may mend it."""
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    await aclose_record_lookup()

    assert await named_record(_FRAME, logger=_LOGGER) == NameUnread()
    assert await _verdict() == _APIS_UNREAD


async def test_v2_frame_selection_does_not_consult_the_legacy_name(
    store: InMemoryMaterialisationStore,
) -> None:
    version_path = f"/v2/datasets/{_FRAME.spec_id}/versions/{_FRAME.content_version}"
    kept_path = f"/v2/datasets/{_DATASET.spec_id}/versions/{_DATASET.content_version}"
    requested: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        if request.url.path == version_path:
            return httpx2.Response(308, headers={"Location": kept_path})
        assert request.url.path.startswith("/api/datasets/")
        return _named()

    set_record_lookup(
        LiveApisClient(
            base_url="https://apis.test",
            transport=StubTransport(reply, apis="https://apis.test"),
            max_attempts=1,
        )
    )
    with lookups_for_call():
        read = await frame_verdict(
            _FRAME.spec_id, _FRAME.content_version, logger=_LOGGER, v2_enabled=True
        )
        assert read.needs_saved_reference
        assert requested == [version_path]
        rollback = await _verdict()

    assert rollback.record is not None
    assert requested[:2] == [version_path, version_path]
    assert len(requested) == 3


async def test_a_client_that_names_no_frames_reads_definitions_and_looks_no_frame_up(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a durable store the process holds the client for definitions alone, until a
    service with a durable store shares it."""
    apis = _Apis()
    _install(apis)
    client = record_lookup._installed.client
    monkeypatch.setattr(record_lookup, "LiveApisClient", lambda **_: client)
    record_lookup._installed.client = None
    record_lookup._installed.names_frames = False
    install_record_lookup(base_url="http://apis.test", names_frames=False)

    assert record_lookup_client() is client
    assert await served_version(_FRAME, logger=_LOGGER) is None
    assert await named_record(_FRAME, logger=_LOGGER) == FrameNotNamed()
    assert apis.paths == []

    install_record_lookup(base_url="http://apis.test", names_frames=True)
    await named_record(_FRAME, logger=_LOGGER)
    assert apis.paths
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


async def test_a_lookup_on_a_client_closed_mid_call_reads_as_unread_with_a_warning(
    store: InMemoryMaterialisationStore, caplog: pytest.LogCaptureFixture
) -> None:
    """A process on its way down closes the client a running call still holds; that
    call warns once, with no stack trace, and retries against a running process."""
    _install(_Apis())
    client = record_lookup._installed.client
    assert client is not None
    await client.aclose()

    with caplog.at_level(logging.WARNING, logger="caller"):
        assert await named_record(_FRAME, logger=_LOGGER) == NameUnread()

    logged = [entry for entry in caplog.records if entry.name == "caller"]
    assert [(entry.levelno, entry.exc_info) for entry in logged] == [(logging.WARNING, None)]


async def test_a_call_reads_each_pair_once_and_keeps_its_verdict(
    store: InMemoryMaterialisationStore,
) -> None:
    """Inside one call, nested calls included, a pair's store read and lookup run once,
    readers running at once share them, and a record written meanwhile leaves the
    verdict as read. The next call reads again."""
    apis = _Apis(name=_problem(410, "artifact_expired"))
    _install(apis)
    written = MintRecord(frame=_FRAME, dataset=_DATASET, options=dict(DEFAULT_MINT_OPTIONS))

    with lookups_for_call():
        assert await asyncio.gather(_verdict(), _verdict()) == [_GONE, _GONE]
        await store.put_mint_record(written)
        with lookups_for_call():
            assert await _verdict() == _GONE
    assert len(apis.paths) == 1

    assert await _verdict() == RecordVerdict(verdict=Verdict.READ, record=written)
    assert len(apis.paths) == 1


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
            [read] = call_verdicts.get().values()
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
