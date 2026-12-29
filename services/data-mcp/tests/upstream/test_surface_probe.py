"""How `UpstreamClient` tells an unmounted Graph surface from a `not_found` for one node."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping

import httpx2
import pytest
from common.apis.auth import TOKEN_HEADER
from common.service.call_limit import CallDeadline
from data_mcp.upstream.client import _PROBE_TIMEOUT_S, UpstreamClient
from data_mcp.upstream.errors import UpstreamError, UpstreamSurfaceUnavailable
from data_mcp.upstream.graph_v2 import DETAIL, NODE, TYPED_NAMES
from testkit.clock import FakeClock
from testkit.stub_transport import off_contract
from testkit.v2_contract import problem_response, service_document

from ..support.upstream_client import _client, _counting_handler, _recording_sleep, _settings

pytestmark = pytest.mark.usefixtures("native_readers")

# The path the client probes for the public Graph prefix.
_PROBE = "/v2"
_ABSENT = off_contract(httpx2.Response(404, content=b"{}"), reason="no route serves the path")
_UNKNOWN_NODE = problem_response("not_found", trace_id="trace-1")
_MOUNTED = httpx2.Response(200, json=service_document())
# An answer that settles nothing about the surface.
_UNAUTHENTICATED = off_contract(
    httpx2.Response(401, content=b"{}"), reason="Cloud Run refuses the call before dfo-apis"
)


async def _read(client: UpstreamClient, *, deadline: CallDeadline | None = None) -> httpx2.Response:
    return await client.request(
        "GET", DETAIL, route=DETAIL, params={"id": "country/XXX"}, deadline=deadline
    )


def _answering(
    probe: httpx2.Response,
) -> tuple[list[httpx2.Request], Callable[[httpx2.Request], httpx2.Response]]:
    """The probes made so far, and a handler answering each with `probe` and every other
    read with `not_found`."""
    probes: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != _PROBE:
            return _UNKNOWN_NODE
        probes.append(request)
        return probe

    return probes, handler


def _yielding(
    probe: httpx2.Response, *, wait: Callable[[], Awaitable[None]]
) -> tuple[list[httpx2.Request], Callable[[httpx2.Request], Awaitable[httpx2.Response]]]:
    """`_answering`, with `wait` awaited inside each probe, and the event loop given up
    before each reply so that several calls are in flight at once."""
    probes, answer = _answering(probe)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0)
        reply = answer(request)
        if request.url.path == _PROBE:
            await wait()
        return reply

    return probes, handler


@pytest.mark.parametrize("mounted", [False, True])
async def test_the_probe_fires_once_and_its_verdict_is_kept(mounted: bool) -> None:
    probes, handler = _answering(_MOUNTED if mounted else _ABSENT)

    async with _client(handler) as client:
        for _ in range(2):
            with pytest.raises(UpstreamError) as raised:
                await _read(client)
            assert isinstance(raised.value, UpstreamSurfaceUnavailable) is not mounted
            assert raised.value.code == ("not_found" if mounted else "surface_unavailable")

    assert len(probes) == 1


async def test_concurrent_first_refusals_fire_one_probe() -> None:
    """The handler yields to the event loop, so several calls reach the unprobed check
    before any of them records a verdict."""
    probes, handler = _yielding(_ABSENT, wait=lambda: asyncio.sleep(0))

    async with _client(handler) as client:
        results = await asyncio.gather(*(_read(client) for _ in range(5)), return_exceptions=True)

    assert all(isinstance(result, UpstreamSurfaceUnavailable) for result in results)
    assert len(probes) == 1


async def test_concurrent_inconclusive_probes_share_one_round_trip() -> None:
    """Callers waiting on an inconclusive probe (401) share it instead of each firing
    their own. A later call, arriving once they have settled, probes again."""
    probes, handler = _yielding(_UNAUTHENTICATED, wait=lambda: asyncio.sleep(0))

    async with _client(handler) as client:
        results = await asyncio.gather(*(_read(client) for _ in range(5)), return_exceptions=True)
        assert len(probes) == 1
        with pytest.raises(UpstreamError) as raised:
            await _read(client)

    for error in [*results, raised.value]:
        assert isinstance(error, UpstreamError)
        assert not isinstance(error, UpstreamSurfaceUnavailable)
    assert len(probes) == 2


async def test_an_inconclusive_probe_leaves_the_verdict_open() -> None:
    """Keeping "surface present" off a 401 would disable the diagnosis for the client's
    whole lifetime, so the next call probes again."""
    answers = iter([_UNAUTHENTICATED, _ABSENT])

    def handler(request: httpx2.Request) -> httpx2.Response:
        return next(answers) if request.url.path == _PROBE else _UNKNOWN_NODE

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await _read(client)
        assert not isinstance(raised.value, UpstreamSurfaceUnavailable)
        assert raised.value.code == "not_found"

        with pytest.raises(UpstreamSurfaceUnavailable):
            await _read(client)


@pytest.mark.parametrize(
    ("time_left_s", "sent_s"),
    [(None, _PROBE_TIMEOUT_S), (2.0, 2.0)],
    ids=["no-deadline", "clipped-to-the-deadline"],
)
async def test_the_probe_carries_its_own_short_timeout(
    time_left_s: float | None, sent_s: float
) -> None:
    """The probe runs outside the retry budget, so it does not take the read timeout."""
    probes, handler = _answering(_ABSENT)
    deadline = None if time_left_s is None else CallDeadline.after(time_left_s, clock=FakeClock())

    async with _client(handler, settings=_settings(upstream_read_timeout_s=50.0)) as client:
        with pytest.raises(UpstreamSurfaceUnavailable):
            await _read(client, deadline=deadline)

    [probe] = probes
    assert probe.extensions["timeout"]["read"] == sent_s
    assert _PROBE_TIMEOUT_S < 50.0


async def test_a_failing_probe_leaves_the_original_refusal_intact() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == _PROBE:
            raise httpx2.ConnectError("probe unreachable")
        return _UNKNOWN_NODE

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await _read(client)

    error = raised.value
    assert not isinstance(error, UpstreamSurfaceUnavailable)
    assert (error.status, error.code, error.trace_id) == (404, "not_found", "trace-1")


async def test_the_probe_carries_the_calls_auth_headers() -> None:
    """An unauthenticated probe would answer 401 rather than 404 once a credential is in
    place, and read as "the surface is fine"."""
    probes, handler = _answering(_ABSENT)

    async def auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer test-token"}

    async with _client(handler, auth=auth) as client:
        with pytest.raises(UpstreamSurfaceUnavailable):
            await _read(client)

    assert [probe.headers.get(TOKEN_HEADER) for probe in probes] == ["Bearer test-token"]


async def test_a_verdict_on_one_surface_does_not_settle_another() -> None:
    """The internal reads probe the public node route, which can be served while a caller
    of the public prefix is told its surface is absent."""
    probed: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == NODE:
            probed.append(NODE)
            return problem_response("request_invalid", parameter="kind")
        if request.url.path == _PROBE:
            probed.append(_PROBE)
            return _ABSENT
        return _UNKNOWN_NODE

    async with _client(handler) as client:
        with pytest.raises(UpstreamSurfaceUnavailable) as raised:
            await _read(client)
        assert raised.value.prefix == "/v2/graph"
        with pytest.raises(UpstreamError) as named:
            await client.request("GET", TYPED_NAMES, route=TYPED_NAMES, params={"name": "Kenya"})

    assert not isinstance(named.value, UpstreamSurfaceUnavailable)
    assert probed == [_PROBE, NODE]


async def test_a_dataset_not_found_is_never_probed() -> None:
    """Every deployment mounts the dataset routes, so a `not_found` there is genuine."""
    path = "/v2/datasets/spec_" + "1" * 32
    calls, handler = _counting_handler(problem_response("not_found"))

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("GET", path, route="/v2/datasets/{id}")

    assert not isinstance(raised.value, UpstreamSurfaceUnavailable)
    assert len(calls) == 1


async def test_surface_unavailable_carries_the_calls_attempts_and_elapsed_time() -> None:
    replies = iter([problem_response("service_unavailable", retry_after=0), _UNKNOWN_NODE])

    def handler(request: httpx2.Request) -> httpx2.Response:
        return _ABSENT if request.url.path == _PROBE else next(replies)

    _delays, sleep = _recording_sleep()

    async with _client(handler, sleep=sleep) as client:
        with pytest.raises(UpstreamSurfaceUnavailable) as raised:
            await _read(client)

    assert raised.value.attempts == 2
    assert raised.value.elapsed_s > 0.0


async def test_the_probe_is_skipped_once_the_deadline_has_passed() -> None:
    clock = FakeClock()
    probes, answer = _answering(_ABSENT)

    def handler(request: httpx2.Request) -> httpx2.Response:
        clock.now += 10.0
        return answer(request)

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await _read(client, deadline=CallDeadline.after(5.0, clock=clock))

    assert probes == []
    assert not isinstance(raised.value, UpstreamSurfaceUnavailable)
    assert raised.value.code == "not_found"


async def test_a_probe_that_outlives_the_deadline_leaves_the_refusal_intact() -> None:
    _probes, handler = _yielding(_ABSENT, wait=lambda: asyncio.sleep(1.0))

    async with _client(handler) as client:
        started = time.monotonic()
        with pytest.raises(UpstreamError) as raised:
            await _read(client, deadline=CallDeadline.after(0.1))
        elapsed = time.monotonic() - started

    assert not isinstance(raised.value, UpstreamSurfaceUnavailable)
    assert raised.value.code == "not_found"
    assert elapsed < 0.5


async def test_waiting_on_another_callers_probe_ends_with_the_deadline() -> None:
    """A call queued behind a slow probe gives up at its own deadline, not the probe's end."""
    probing, release = asyncio.Event(), asyncio.Event()

    async def held() -> None:
        probing.set()
        await release.wait()

    probes, handler = _yielding(_ABSENT, wait=held)

    async with _client(handler) as client:
        unbounded = asyncio.create_task(_read(client))
        await probing.wait()
        with pytest.raises(UpstreamError) as raised:
            await _read(client, deadline=CallDeadline.after(0.1))
        # The first caller's probe is still running when the second gives up.
        assert not unbounded.done()
        release.set()
        with pytest.raises(UpstreamSurfaceUnavailable):
            await unbounded

    assert not isinstance(raised.value, UpstreamSurfaceUnavailable)
    assert raised.value.code == "not_found"
    assert len(probes) == 1
