"""Rollback coverage for the common client and record readers."""

from __future__ import annotations

import asyncio
import logging
import time

import httpx2
import pytest
from common.apis.auth import ApisAuthError
from common.apis.client import LiveApisClient
from common.apis.legacy.datasets import LegacyDatasetsClient
from common.materialisation.records import record_lookup
from common.materialisation.records.legacy.named_record import named_record
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    NameOutsideContract,
    NameUnread,
    aclose_record_lookup,
    install_record_lookup,
    record_lookup_client,
    served_version,
    set_record_lookup,
)
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
)
from common.materialisation.stores.holder import frame_mint_record
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline, use_call_deadline
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

from .test_record_lookup import (
    _APIS_UNREAD,
    _AS_GIVEN,
    _COLUMNS,
    _DATASET,
    _FILE_RENDERING,
    _FRAME,
    _GROUPBY,
    _LOGGER,
    _NAME,
    _SPEC,
    _Apis,
    _install,
    _named,
    _verdict,
)
from .test_record_lookup import (
    store as store,  # noqa: PLC0414 -- register the shared pytest fixture
)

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


_GONE = RecordVerdict(verdict=Verdict.GONE)


_REVOKED = RecordVerdict(verdict=Verdict.REVOKED)


def _problem(status: int, code: str, *, retryable: bool = False) -> httpx2.Response:
    return httpx2.Response(
        status, json={"code": code, "retryable": retryable, "detail": code, "status": status}
    )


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

    async def broken(self, **_: object) -> None:
        raise KeyError("lookup fault")

    _install(_Apis())
    client = record_lookup._installed.client
    assert client is not None
    monkeypatch.setattr(LegacyDatasetsClient, "read_rendering_name", broken)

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

    async def failing(self, **_: object) -> None:
        raise fault

    _install(_Apis())
    client = record_lookup._installed.client
    assert client is not None
    monkeypatch.setattr(LegacyDatasetsClient, "read_rendering_name", failing)

    with caplog.at_level(logging.WARNING, logger="caller"):
        assert await named_record(_FRAME, logger=_LOGGER) == NameUnread()
        assert await _verdict() == _APIS_UNREAD

    assert [entry.levelno for entry in caplog.records if entry.name == "caller"] == [
        logging.WARNING
    ] * 2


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
