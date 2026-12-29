"""What a read of dfo-apis' version route that ends without the version says of a frame, and
which reads one call shares (`common.materialisation.records.record_lookup`)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

import httpx2
import pytest
from common.apis.auth import ApisAuthError
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_lookup
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
)
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline, use_call_deadline
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response, version_facts

_FRAME = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
_LOGGER = logging.getLogger("caller")
_UNREAD = RecordVerdict(verdict=Verdict.RETRY, service="dfo-apis")
_UNVERIFIED = RecordVerdict(verdict=Verdict.UNDECODABLE, reason="version_unverified")
_SERVED = RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, version=_FRAME)
_NOT_NAMED = RecordVerdict(verdict=Verdict.SEND_AS_GIVEN)


@pytest.fixture(autouse=True)
def store(native_readers: None) -> Iterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


@pytest.fixture(autouse=True)
async def _no_lookup_left() -> object:
    yield
    await reset_record_lookup()


def _client(
    reply: Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]],
    **options: Any,
) -> LiveApisClient:
    return LiveApisClient(
        base_url="https://apis.test",
        transport=StubTransport(reply, apis="https://apis.test"),
        max_attempts=1,
        **options,
    )


def _install(answer: httpx2.Response | Exception) -> list[str]:
    """Install a lookup every read of which `answer` ends, and return the paths it is asked."""
    asked: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        if isinstance(answer, Exception):
            raise answer
        return answer

    set_record_lookup(_client(reply))
    return asked


async def _verdict() -> RecordVerdict:
    return await frame_verdict(_FRAME.spec_id, _FRAME.content_version, logger=_LOGGER)


def _levels(caplog: pytest.LogCaptureFixture) -> list[int]:
    return [entry.levelno for entry in caplog.records if entry.name == _LOGGER.name]


def _bare(status: int) -> httpx2.Response:
    return off_contract(
        httpx2.Response(status, text="no problem document"), reason="a gateway's own answer"
    )


@pytest.mark.parametrize(
    ("answer", "verdict", "level"),
    [
        pytest.param(httpx2.ConnectError("refused"), _UNREAD, logging.WARNING, id="unreachable"),
        pytest.param(_bare(401), _UNREAD, logging.WARNING, id="token-refused"),
        pytest.param(_bare(408), _UNREAD, logging.WARNING, id="request-timeout"),
        pytest.param(_bare(429), _UNREAD, logging.WARNING, id="rate-limited"),
        pytest.param(_bare(500), _UNREAD, logging.WARNING, id="server-error"),
        pytest.param(_bare(502), _UNREAD, logging.WARNING, id="gateway-failed"),
        pytest.param(_bare(403), _UNVERIFIED, logging.ERROR, id="credentials-refused"),
        pytest.param(_bare(404), _UNVERIFIED, logging.ERROR, id="no-problem-code"),
        pytest.param(_bare(425), _UNVERIFIED, logging.ERROR, id="too-early"),
        pytest.param(
            httpx2.DecodingError("bad gzip"), _UNVERIFIED, logging.ERROR, id="undecodable-body"
        ),
        pytest.param(
            httpx2.TooManyRedirects("loop"), _UNVERIFIED, logging.ERROR, id="redirect-loop"
        ),
        pytest.param(
            off_contract(
                httpx2.Response(200, json={"id": _FRAME.content_version}),
                reason="a version that names no dataset",
            ),
            _UNVERIFIED,
            logging.ERROR,
            id="outside-the-contract",
        ),
    ],
)
async def test_a_failure_a_retry_may_mend_is_unread_and_any_other_leaves_the_pair_unverified(
    answer: httpx2.Response | Exception,
    verdict: RecordVerdict,
    level: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    asked = _install(answer)

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        assert await _verdict() == verdict

    assert _levels(caplog) == [level]
    assert asked == [f"/v2/datasets/{_FRAME.spec_id}/versions/{_FRAME.content_version}"]


async def test_a_fault_in_the_lookups_own_code_leaves_the_pair_unverified_with_a_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The fault passes through the client as raised, and reads the same each time."""
    _install(KeyError("lookup fault"))

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        assert await _verdict() == _UNVERIFIED

    (logged,) = (entry for entry in caplog.records if entry.name == _LOGGER.name)
    assert logged.levelno == logging.ERROR
    assert logged.exc_info is not None


async def test_a_lookup_whose_credential_cannot_be_made_is_unread_and_asks_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    asked: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return problem_response("version_unknown")

    async def unminted() -> dict[str, str]:
        raise ApisAuthError("no token")

    set_record_lookup(_client(reply, auth=unminted))

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        assert await _verdict() == _UNREAD

    assert _levels(caplog) == [logging.WARNING]
    assert asked == []


async def test_a_lookup_ends_with_the_calls_deadline() -> None:
    """Sleeps for the deadline below (0.6 s) to show the lookup stops at it."""

    async def slow(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        return httpx2.Response(200, json=version_facts(_FRAME.spec_id, _FRAME.content_version))

    set_record_lookup(_client(slow))
    started = time.monotonic()

    with use_call_deadline(CallDeadline.after(0.6)):
        assert await _verdict() == _UNREAD

    assert time.monotonic() - started < 2


async def test_a_lookup_after_the_process_closed_it_reads_as_unread() -> None:
    """A call still running while the process shuts down cannot tell whether the version is
    served, so a retry against a running process may mend it."""
    install_record_lookup(base_url="http://apis.test", names_frames=True)
    await aclose_record_lookup()

    assert await _verdict() == _UNREAD


async def test_a_lookup_on_a_client_closed_mid_call_is_unread_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(lambda _: problem_response("version_unknown"))
    set_record_lookup(client)
    await client.aclose()

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        assert await _verdict() == _UNREAD

    logged = [entry for entry in caplog.records if entry.name == _LOGGER.name]
    assert [(entry.levelno, entry.exc_info) for entry in logged] == [(logging.WARNING, None)]


async def test_a_client_no_service_names_frames_through_looks_no_frame_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process without a durable store holds the client for definitions alone, until a
    service with a durable store shares it."""
    asked = _install(httpx2.Response(200, json=version_facts(*_FRAME.model_dump().values())))
    client = record_lookup.record_lookup_client()
    set_record_lookup(None)
    monkeypatch.setattr(record_lookup, "LiveApisClient", lambda **_: client)
    install_record_lookup(base_url="https://apis.test", names_frames=False)

    assert record_lookup.record_lookup_client() is client
    assert await _verdict() == _NOT_NAMED
    assert asked == []

    install_record_lookup(base_url="https://apis.test", names_frames=True)
    assert await _verdict() == _SERVED
    assert len(asked) == 1


async def test_a_call_reads_each_pair_once_and_keeps_its_verdict(
    store: InMemoryMaterialisationStore,
) -> None:
    """Inside one call, nested calls included, a pair's store read and lookup run once,
    readers running at once share them, and a record written meanwhile leaves the verdict
    as read. The next call reads again."""
    asked = _install(problem_response("version_expired"))
    written = MintRecord(frame=_FRAME, dataset=_FRAME, options=dict(DEFAULT_MINT_OPTIONS))

    with lookups_for_call():
        assert await asyncio.gather(_verdict(), _verdict()) == [_SERVED, _SERVED]
        await store.put_mint_record(written)
        with lookups_for_call():
            assert await _verdict() == _SERVED
    assert len(asked) == 1

    assert await _verdict() == RecordVerdict(verdict=Verdict.READ, record=written)
    assert len(asked) == 1
