"""What the assembler refuses before any call, which calls it repeats, and what it logs."""

import dataclasses
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError, AuthProvider
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.refusal import RetryMode
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import Caller, Refusal
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.settings import Settings
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

pytestmark = pytest.mark.usefixtures("native_readers")

_CATALOGUE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "release.json").read_text(encoding="utf-8")
)
_COMPONENT = "comp_" + "7" * 26
_FRAME = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}
_CREATE = {"type": "line_chart", "frame_ref": _FRAME, "select": {"stat_var": "ODA"}}

type Handler = Callable[[httpx2.Request], httpx2.Response]
type Call = Callable[[PlatformAssembler], Awaitable[object]]


def _described(assembler: PlatformAssembler) -> Awaitable[object]:
    return assembler.get_component(component_id=_COMPONENT)


def _viewed(assembler: PlatformAssembler) -> Awaitable[object]:
    return assembler.get_frame_view(frame_ref=_FRAME)


def _created(assembler: PlatformAssembler) -> Awaitable[object]:
    return assembler.create_component(intent=_CREATE, caller=Caller.EXTERNAL)


def _assembler(
    handler: Handler,
    *,
    delays: list[float] | None = None,
    auth: AuthProvider | None = None,
    **overrides: Any,
) -> PlatformAssembler:
    """An assembler over `handler` that keeps each wait between two attempts in `delays`."""
    settings = Settings(
        **{"upstream_max_attempts": 3, "upstream_backoff_base_s": 0.01, **overrides}
    )

    async def sleep(seconds: float) -> None:
        if delays is not None:
            delays.append(seconds)

    return PlatformAssembler(
        settings=settings,
        auth=auth,
        sleep=sleep,
        transport=StubTransport(handler, apis=settings.dfo_apis_url),
    )


async def _refused(
    handler: Handler, call: Call = _described, **overrides: Any
) -> tuple[Refusal, list[httpx2.Request]]:
    """The refusal `call` answers over `handler`, and each request it sent."""
    sent: list[httpx2.Request] = []

    def kept(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return handler(request)

    async with _assembler(kept, **overrides) as assembler:
        reply = await call(assembler)
    assert isinstance(reply, Refusal), reply
    return reply, sent


def _unasked(request: httpx2.Request) -> httpx2.Response:
    raise AssertionError(f"dfo-apis must not be called: {request.method} {request.url.path}")


# An id a caller sends becomes part of a request path, so one that could change the route
# is refused before any call.
@pytest.mark.parametrize(
    "component_id",
    [
        "",
        "   ",
        "component_1",
        "../../datasets/spec_1/cv_1",
        "cmp_bad/segment",
        "cmp_bad?revision=1",
        "cmp_bad#fragment",
        "cmp_%2Fdatasets",
        "cmp_" + "a" * 65,
        _COMPONENT + "/fix",
    ],
)
@pytest.mark.parametrize("call", ["describe", "revise"])
async def test_a_malformed_component_id_is_refused_before_any_call(
    call: str, component_id: str
) -> None:
    async def asked(assembler: PlatformAssembler) -> object:
        if call == "describe":
            return await assembler.get_component(component_id=component_id)
        return await assembler.revise_component(
            component_id=component_id,
            patch={"title": "New"},
            write_token="",
            caller=Caller.EXTERNAL,
        )

    refusal, _ = await _refused(_unasked, asked)

    assert (refusal.error, refusal.retry) == ("request_invalid", RetryMode.DO_NOT_RETRY)
    assert refusal.pointer == "/component_id"


@pytest.mark.parametrize(
    ("frame_ref", "field"),
    [
        ({"content_version": _FRAME["content_version"]}, "spec_id"),
        *(
            ({**_FRAME, field: prefix + rest}, field)
            for field, prefix in (("spec_id", "spec_"), ("content_version", "cv_"))
            for rest in (
                "../components/cmp_1",
                "bad/segment",
                "bad?query=1",
                "bad#fragment",
                "%2Fcomponents",
                "a" * 65,
            )
        ),
        ({**_FRAME, "spec_id": ""}, "spec_id"),
        ({**_FRAME, "content_version": ""}, "content_version"),
    ],
)
@pytest.mark.parametrize("call", ["describe", "create"])
async def test_a_malformed_frame_ref_is_refused_before_any_call(
    call: str, frame_ref: Mapping[str, str], field: str
) -> None:
    async def asked(assembler: PlatformAssembler) -> object:
        if call == "describe":
            return await assembler.get_frame_view(frame_ref=frame_ref)
        return await assembler.create_component(
            intent={**_CREATE, "frame_ref": frame_ref}, caller=Caller.EXTERNAL
        )

    refusal, _ = await _refused(_unasked, asked)

    assert (refusal.error, refusal.retry) == ("request_invalid", RetryMode.DO_NOT_RETRY)
    assert refusal.pointer == f"/frame_ref/{field}"


@pytest.mark.parametrize("failure", [httpx2.ConnectError, httpx2.ReadTimeout])
async def test_a_read_that_gets_no_answer_is_repeated_up_to_the_limit(
    failure: type[httpx2.TransportError],
) -> None:
    def unanswered(request: httpx2.Request) -> httpx2.Response:
        raise failure("no answer", request=request)

    delays: list[float] = []
    refusal, sent = await _refused(unanswered, delays=delays)

    assert (refusal.error, refusal.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)
    assert (len(sent), len(delays)) == (3, 2)


@pytest.mark.parametrize(
    ("code", "attempts"),
    [
        ("service_unavailable", 3),
        ("internal_error", 3),
        # The caller's own limit: its action is `retry`, and the caller decides when.
        ("rate_limited", 1),
        ("not_found", 1),
    ],
)
async def test_a_problem_is_repeated_only_when_a_5xx_says_to_retry(
    code: str, attempts: int
) -> None:
    # No wait stated, so only the client's own rule stops a repeat.
    waits = {"retry_after": 0} if code != "not_found" else {}
    refusal, sent = await _refused(lambda _request: problem_response(code, **waits))

    assert refusal.error == code
    assert len(sent) == attempts


async def test_a_5xx_problem_that_says_to_stop_is_sent_once() -> None:
    def stopped(_request: httpx2.Request) -> httpx2.Response:
        served = problem_response("internal_error", retry_after=0)
        return off_contract(
            httpx2.Response(
                served.status_code, headers=served.headers, json={**served.json(), "action": "stop"}
            ),
            reason="the contract gives every 5xx problem the action retry today",
        )

    _, sent = await _refused(stopped)

    assert len(sent) == 1


async def test_the_wait_between_attempts_doubles_up_to_its_random_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("common.http.random.uniform", lambda _low, high: high)

    def unanswered(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no answer", request=request)

    delays: list[float] = []
    await _refused(
        unanswered, delays=delays, upstream_backoff_base_s=1.0, upstream_retry_budget_s=100.0
    )

    assert delays == [1.0, 2.0]


async def test_a_call_whose_credential_cannot_be_made_sends_nothing_and_can_be_repeated() -> None:
    async def no_token() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    refusal, _ = await _refused(_unasked, auth=no_token)

    assert (refusal.error, refusal.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)


async def test_an_authorization_the_auth_hook_sends_moves_to_the_cloud_run_header() -> None:
    """`Authorization` on these routes is the visitor's."""
    sent: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=_CATALOGUE)

    async def auth() -> Mapping[str, str]:
        return {"Authorization": "Bearer workload.email.signature"}

    async with _assembler(reply, auth=auth) as assembler:
        await assembler.release()

    (request,) = sent
    assert "authorization" not in request.headers
    assert request.headers[TOKEN_HEADER] == "Bearer workload.email.signature"
    assert request.headers[SERVICE_TOKEN_HEADER] == "workload.email.signature"


async def test_a_catalogue_read_raises_the_failure_that_ended_it() -> None:
    """Startup retries a platform that did not answer, and tells it from one that refused."""

    def unanswered(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no answer", request=request)

    async with _assembler(unanswered) as assembler:
        with pytest.raises(PlatformTransportError):
            await assembler.release()
    async with _assembler(lambda _request: problem_response("forbidden")) as assembler:
        with pytest.raises(PlatformError) as raised:
            await assembler.release()

    assert not isinstance(raised.value, PlatformTransportError)
    assert (raised.value.status, raised.value.code) == (403, "forbidden")


async def test_a_problems_trace_id_is_logged_and_stays_out_of_the_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace_id = "41d94ed2" * 4

    with caplog.at_level(logging.WARNING, logger="presentation_mcp.assembler.client"):
        refusal, _ = await _refused(
            lambda _request: problem_response("internal_error", trace_id=trace_id)
        )

    assert trace_id not in json.dumps(dataclasses.asdict(refusal))
    [record] = caplog.records
    assert trace_id in record.getMessage()
    assert "internal_error" in record.getMessage()


class _UnreadStore(InMemoryMaterialisationStore):
    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        raise OSError("storage unreachable")


@pytest.fixture
def unread_store() -> Iterator[None]:
    """A frame store whose records cannot be read just now."""
    set_store(_UnreadStore())
    yield
    set_store(None)


@pytest.mark.usefixtures("unread_store")
@pytest.mark.parametrize("call", [_viewed, _created], ids=["describe", "create"])
async def test_a_frame_whose_record_cannot_be_read_just_now_refuses_retryably_unsent(
    call: Call, caplog: pytest.LogCaptureFixture
) -> None:
    """A store that failed one read may serve the next, so no pair is sent that dfo-apis may
    hold under another id."""
    with caplog.at_level(logging.WARNING, logger="presentation_mcp.assembler.client"):
        refusal, _ = await _refused(_unasked, call)

    assert (refusal.error, refusal.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)
    [record] = caplog.records
    assert isinstance(record.exc_info and record.exc_info[1], OSError)
