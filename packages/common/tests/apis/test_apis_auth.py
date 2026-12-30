"""`common.apis.auth`: minting, caching and refreshing the Cloud Run ID token."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Callable, Mapping
from types import SimpleNamespace

import httpx2
import pytest
import requests
from common.apis.auth import (
    ACCESS_ID_HEADER,
    ACCESS_SECRET_HEADER,
    METADATA_IDENTITY_URL,
    REFRESH_MARGIN_S,
    SERVICE_TOKEN_HEADER,
    TOKEN_HEADER,
    ApisAuthError,
    IdTokenProvider,
    ImpersonatedTokenProvider,
    apis_auth_provider,
    mints_tokens,
)
from google.auth.exceptions import RefreshError
from testkit.clock import FakeClock
from testkit.stub_transport import StubTransport

AUDIENCE = "https://dfo-dev-apis-abc123.a.run.app"
NOW = 1_800_000_000.0


def jwt(claims: object) -> str:
    """A JWT-shaped string carrying `claims`, with a dummy header and signature."""
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"eyJhbGciOiJSUzI1NiJ9.{payload}.c2ln"


class Metadata:
    """A metadata server that answers each request with the next token, expiring an hour on."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self.requests: list[httpx2.Request] = []
        self._clock = clock

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        token = jwt({"n": len(self.requests), "exp": int(self._clock()) + 3600})
        return httpx2.Response(200, text=token)


def provider(
    handler: Callable[[httpx2.Request], httpx2.Response], clock: Callable[[], float] = lambda: NOW
) -> IdTokenProvider:
    return IdTokenProvider(
        audience=AUDIENCE, transport=StubTransport(handler, apis=None), clock=clock
    )


def token_number(headers: Mapping[str, str]) -> int:
    scheme, token = headers[TOKEN_HEADER].split(" ")
    assert scheme == "Bearer"
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["n"]


async def test_mints_from_the_metadata_server_for_the_audience() -> None:
    clock = FakeClock(NOW)
    metadata = Metadata(clock)

    headers = await provider(metadata, clock)()

    (request,) = metadata.requests
    assert str(request.url.copy_with(query=None)) == METADATA_IDENTITY_URL
    assert dict(request.url.params) == {"audience": AUDIENCE, "format": "full"}
    assert request.headers["Metadata-Flavor"] == "Google"
    assert list(headers) == [TOKEN_HEADER]
    assert token_number(headers) == 1


async def test_caches_the_token_until_the_refresh_margin_then_mints_again() -> None:
    clock = FakeClock(NOW)
    metadata = Metadata(clock)
    auth = provider(metadata, clock)

    first = await auth()
    clock.now = NOW + 3600 - REFRESH_MARGIN_S - 1
    cached = await auth()
    clock.now = NOW + 3600 - REFRESH_MARGIN_S
    refreshed = await auth()

    assert [token_number(h) for h in (first, cached, refreshed)] == [1, 1, 2]
    assert len(metadata.requests) == 2


async def test_concurrent_calls_on_a_stale_cache_share_one_request() -> None:
    clock = FakeClock(NOW)
    metadata = Metadata(clock)
    release = asyncio.Event()

    async def slow(request: httpx2.Request) -> httpx2.Response:
        await release.wait()
        return metadata(request)

    auth = IdTokenProvider(audience=AUDIENCE, transport=StubTransport(slow, apis=None), clock=clock)
    calls = [asyncio.create_task(auth()) for _ in range(5)]
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*calls)

    assert len(metadata.requests) == 1
    assert {token_number(h) for h in results} == {1}


def _raise_connect_error(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("no route to metadata.google.internal", request=request)


def _raise_decoding_error(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.DecodingError("bad gzip", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        _raise_connect_error,
        _raise_decoding_error,
        lambda _: httpx2.Response(500, text="internal error"),
        lambda _: httpx2.Response(404, text="not found"),
        lambda _: httpx2.Response(200, text="not-a-jwt"),
        lambda _: httpx2.Response(200, text=jwt({"sub": "no exp"})),
        lambda _: httpx2.Response(200, text=jwt({"exp": "soon"})),
        lambda _: httpx2.Response(200, text="a.!!!.c"),
    ],
    ids=[
        "unreachable",
        "undecodable",
        "5xx",
        "4xx",
        "not-a-jwt",
        "no-exp",
        "exp-not-a-number",
        "bad-base64",
    ],
)
async def test_a_metadata_failure_raises_and_logs(
    handler: Callable[[httpx2.Request], httpx2.Response], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="common.apis.auth"), pytest.raises(ApisAuthError):
        await provider(handler)()

    assert caplog.records


async def test_a_failed_refresh_sends_the_held_token_until_its_exp(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock(NOW)
    metadata = Metadata(clock)
    down = False

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, text="unavailable") if down else metadata(request)

    auth = provider(handler, clock)
    await auth()
    down = True
    clock.now = NOW + 3600 - 1

    with caplog.at_level(logging.WARNING, logger="common.apis.auth"):
        held = await auth()

    assert token_number(held) == 1
    assert any(record.levelno == logging.WARNING for record in caplog.records)

    clock.now = NOW + 3600
    with pytest.raises(ApisAuthError):
        await auth()


async def test_one_failed_refresh_covers_the_callers_queued_behind_it() -> None:
    clock = FakeClock(NOW)
    metadata = Metadata(clock)
    down = False
    release = asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if not down:
            return metadata(request)
        metadata.requests.append(request)
        await release.wait()
        return httpx2.Response(503, text="unavailable")

    auth = provider(handler, clock)
    await auth()
    down = True
    clock.now = NOW + 3600 - REFRESH_MARGIN_S

    calls = [asyncio.create_task(auth()) for _ in range(5)]
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*calls)

    assert len(metadata.requests) == 2
    assert {token_number(h) for h in results} == {1}


async def test_off_cloud_run_the_provider_adds_no_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("CLOUD_RUN_JOB", raising=False)
    monkeypatch.delenv("APIS_SERVICE_ACCOUNT", raising=False)

    auth = apis_auth_provider(base_url=AUDIENCE)

    assert not isinstance(auth, IdTokenProvider)
    assert await auth() == {}
    assert not mints_tokens()


ACCOUNT = "dev-caller@example-project.iam.gserviceaccount.com"


@pytest.fixture
def _off_cloud_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("CLOUD_RUN_JOB", raising=False)
    monkeypatch.setenv("APIS_SERVICE_ACCOUNT", ACCOUNT)
    monkeypatch.setenv("APIS_ID_TOKEN_AUDIENCE", AUDIENCE)


class Google:
    """Google's IAM Credentials API, answering `token` or raising."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answer: str | Exception) -> None:
        self.asked: list[dict[str, object]] = []
        monkeypatch.setattr("google.auth.default", lambda **_: (object(), None))
        monkeypatch.setattr("common.apis.auth.Credentials", self._account)
        monkeypatch.setattr("common.apis.auth.IDTokenCredentials", self._identity)
        self._answer = answer

    def _account(self, *, target_principal: str, **_: object) -> str:
        return target_principal

    def _identity(self, account: str, **options: object) -> SimpleNamespace:
        self.asked.append({"account": account, **options})

        def refresh(_: object) -> None:
            if isinstance(self._answer, Exception):
                raise self._answer

        return SimpleNamespace(refresh=refresh, token=self._answer)


@pytest.mark.usefixtures("_off_cloud_run")
async def test_off_cloud_run_a_named_account_is_impersonated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = jwt({"exp": int(time.time()) + 3600})
    google = Google(monkeypatch, token)

    auth = apis_auth_provider(base_url="http://localhost:8083")

    assert isinstance(auth, ImpersonatedTokenProvider)
    assert mints_tokens()
    assert [await auth(), await auth()] == [{TOKEN_HEADER: f"Bearer {token}"}] * 2
    # One mint: the second call sends the held token.
    assert google.asked == [
        {"account": ACCOUNT, "target_audience": AUDIENCE, "include_email": True}
    ]


@pytest.mark.parametrize(
    "answer",
    [RefreshError("not allowed"), requests.ConnectionError("reset"), "no jwt"],
    ids=["refused", "unreachable", "malformed"],
)
@pytest.mark.usefixtures("_off_cloud_run")
async def test_an_account_that_cannot_be_impersonated_is_an_auth_error(
    monkeypatch: pytest.MonkeyPatch, answer: str | Exception
) -> None:
    Google(monkeypatch, answer)

    with pytest.raises(ApisAuthError):
        await apis_auth_provider(base_url=AUDIENCE)()


@pytest.mark.usefixtures("_off_cloud_run")
def test_impersonation_needs_the_audience(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APIS_ID_TOKEN_AUDIENCE")

    with pytest.raises(ValueError, match="APIS_ID_TOKEN_AUDIENCE"):
        apis_auth_provider(base_url="http://localhost:8083")


@pytest.mark.parametrize(
    ("env_var", "base_url"),
    [
        ("K_SERVICE", AUDIENCE),
        ("K_SERVICE", f"{AUDIENCE}/"),
        ("K_SERVICE", f"{AUDIENCE}/api/search?q=x"),
        ("CLOUD_RUN_JOB", AUDIENCE),
    ],
    ids=str,
)
async def test_on_cloud_run_the_audience_is_the_base_url_origin(
    env_var: str, base_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("CLOUD_RUN_JOB", raising=False)
    monkeypatch.setenv(env_var, "dfo-dev-ai")

    auth = apis_auth_provider(base_url=base_url)

    assert isinstance(auth, IdTokenProvider)
    assert auth.audience == AUDIENCE


_PUBLIC = "https://api-trial-services.example.org"


def _at_public_address(monkeypatch: pytest.MonkeyPatch, **settings: str) -> Metadata:
    """Run on Cloud Run under `settings`, with the metadata server this returns."""
    monkeypatch.setenv("K_SERVICE", "dfo-dev-ai")
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    metadata = Metadata(lambda: NOW)
    mint = IdTokenProvider

    def build(*, audience: str) -> IdTokenProvider:
        return mint(audience=audience, transport=StubTransport(metadata, apis=None), clock=_now)

    monkeypatch.setattr("common.apis.auth.IdTokenProvider", build)
    return metadata


def _now() -> float:
    return NOW


async def test_at_the_public_address_every_call_proves_the_service_and_opens_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _at_public_address(
        monkeypatch,
        APIS_PUBLIC_ADDRESS="true",
        APIS_ID_TOKEN_AUDIENCE=f"{AUDIENCE}/",
        APIS_ACCESS_CLIENT_ID="id",
        APIS_ACCESS_CLIENT_SECRET="secret\n",
    )

    headers = await apis_auth_provider(base_url=_PUBLIC)()

    assert metadata.requests[0].url.params["audience"] == AUDIENCE
    assert headers == {
        TOKEN_HEADER: headers[TOKEN_HEADER],
        SERVICE_TOKEN_HEADER: headers[TOKEN_HEADER].removeprefix("Bearer "),
        ACCESS_ID_HEADER: "id",
        ACCESS_SECRET_HEADER: "secret",
    }


async def test_the_public_address_works_without_access(monkeypatch: pytest.MonkeyPatch) -> None:
    _at_public_address(monkeypatch, APIS_PUBLIC_ADDRESS="true", APIS_ID_TOKEN_AUDIENCE=AUDIENCE)

    headers = await apis_auth_provider(base_url=_PUBLIC)()

    assert set(headers) == {TOKEN_HEADER, SERVICE_TOKEN_HEADER}


@pytest.mark.parametrize(
    "settings",
    [
        {"APIS_PUBLIC_ADDRESS": "true"},
        {"APIS_PUBLIC_ADDRESS": "true", "APIS_ID_TOKEN_AUDIENCE": "dfo-apis.example.run.app"},
        {"APIS_ID_TOKEN_AUDIENCE": "dfo-apis.example.run.app"},
    ],
    ids=["unset", "no-scheme", "no-scheme-at-the-old-address"],
)
def test_an_audience_dfo_apis_would_refuse_is_refused_by_name(
    settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_public_address(monkeypatch, **settings)

    with pytest.raises(ValueError, match="APIS_ID_TOKEN_AUDIENCE"):
        apis_auth_provider(base_url=_PUBLIC)


@pytest.mark.parametrize("value", ["True", "1", "yes"])
def test_a_public_address_setting_that_is_no_true_or_false_is_refused(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_public_address(monkeypatch, APIS_PUBLIC_ADDRESS=value)

    with pytest.raises(ValueError, match="APIS_PUBLIC_ADDRESS"):
        apis_auth_provider(base_url=_PUBLIC)


def test_an_access_secret_no_header_takes_is_refused_without_its_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _at_public_address(
        monkeypatch,
        APIS_PUBLIC_ADDRESS="true",
        APIS_ID_TOKEN_AUDIENCE=AUDIENCE,
        APIS_ACCESS_CLIENT_ID="id",
        APIS_ACCESS_CLIENT_SECRET="top\nsecret",
    )

    with pytest.raises(ValueError, match="APIS_ACCESS_CLIENT_SECRET") as refused:
        apis_auth_provider(base_url=_PUBLIC)

    assert "top" not in str(refused.value)


@pytest.mark.parametrize(
    "settings",
    [
        {"APIS_PUBLIC_ADDRESS": "true", "APIS_ACCESS_CLIENT_ID": "id"},
        {"APIS_PUBLIC_ADDRESS": "true", "APIS_ACCESS_CLIENT_SECRET": "secret"},
        {"APIS_ACCESS_CLIENT_ID": "id", "APIS_ACCESS_CLIENT_SECRET": "secret"},
    ],
    ids=["no-secret", "no-id", "not-the-public-address"],
)
def test_incomplete_access_settings_are_refused(
    settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_public_address(monkeypatch, APIS_ID_TOKEN_AUDIENCE=AUDIENCE, **settings)

    with pytest.raises(ValueError, match="APIS_ACCESS_CLIENT_ID"):
        apis_auth_provider(base_url=_PUBLIC)


@pytest.mark.parametrize("value", ["", "false"])
async def test_any_other_public_address_setting_sends_the_id_token_alone(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_public_address(monkeypatch, APIS_PUBLIC_ADDRESS=value)

    assert set(await apis_auth_provider(base_url=AUDIENCE)()) == {TOKEN_HEADER}
