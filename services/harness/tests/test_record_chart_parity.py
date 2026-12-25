"""The chart parity recorder writes to the origin it records from, so it takes none for granted,
and what it writes is committed, so it holds no principal, token or signed link."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from .support.cards import chart_parity, chart_parity_platform, record_chart_parity

_REFRESH, _CALLER, _BEARER = "refresh-secret", "caller-secret", "visitor.token.secret"
_SENT = {
    "x-dfo-principal": _REFRESH,
    "x-dfo-caller-principal": _CALLER,
    "x-dfo-caller": "ip:" + "0" * 32,
    "authorization": f"Bearer {_BEARER}",
}
_SIGNED = "?X-Goog-Credential=someone&X-Goog-Signature=5167"
_LOCAL = "http://127.0.0.1:9"
_APIS = chart_parity_platform._APIS_ORIGIN


@pytest.mark.parametrize("argv", [[], ["--fresh"], ["--origin", ""]])
def test_the_recorder_refuses_to_run_without_an_origin(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    def sent(*args: object, **kwargs: object) -> None:
        raise AssertionError("the recorder sent a request with no origin")

    # An origin in the environment is no substitute for the argument.
    monkeypatch.setenv("CHART_PARITY_APIS_URL", "http://localhost:8083")
    monkeypatch.setattr(urllib.request, "urlopen", sent)
    monkeypatch.setattr("sys.argv", ["record_chart_parity.py", *argv])

    with pytest.raises(SystemExit) as stopped:
        record_chart_parity.main()

    assert stopped.value.code == 2


@pytest.mark.parametrize("missing", chart_parity.PRINCIPALS)
def test_the_recorder_refuses_to_run_without_a_principal(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    def sent(*args: object, **kwargs: object) -> None:
        raise AssertionError("the recorder sent a request with no principal")

    for name in chart_parity.PRINCIPALS:
        monkeypatch.setenv(name, "a-principal")
    monkeypatch.delenv(missing)
    monkeypatch.setattr(urllib.request, "urlopen", sent)
    monkeypatch.setattr("sys.argv", ["record_chart_parity.py", "--origin", _LOCAL])

    with pytest.raises(SystemExit) as stopped:
        record_chart_parity.main()

    assert stopped.value.code == 2


def _recording(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    answer: Callable[[httpx2.Request], httpx2.Response],
) -> tuple[chart_parity_platform.Platform, list[httpx2.Request]]:
    """A platform recording `answer`'s replies into `folder`, and the requests that
    reached it."""
    reached: list[httpx2.Request] = []

    async def send(_: object, request: httpx2.Request) -> httpx2.Response:
        reached.append(request)
        return answer(request)

    monkeypatch.setattr(chart_parity_platform, "_REAL_SEND", send)
    return chart_parity_platform.Platform(folder, record=True), reached


@pytest.mark.parametrize(
    ("link", "link_origin"),
    [
        ("https://storage.googleapis.com/bucket/data.csv", ""),
        (f"{_LOCAL}/download/data.csv", _LOCAL),
    ],
    ids=["object-store", "local-host"],
)
@pytest.mark.parametrize("carried", ["redirect", "body"])
async def test_a_recording_keeps_no_principal_token_or_signed_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, link: str, link_origin: str, carried: str
) -> None:
    signed = link + _SIGNED

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("data.csv"):
            return httpx2.Response(200, headers={"content-type": "text/csv"}, content=b"a")
        if carried == "redirect":
            return httpx2.Response(302, headers={"location": signed})
        return httpx2.Response(200, json={"files": [{"href": signed}], "write_token": "cmw_live"})

    monkeypatch.setattr(chart_parity_platform, "_LINK_ORIGIN", link_origin)
    recording, reached = _recording(monkeypatch, tmp_path, answer)
    transport = httpx2.AsyncHTTPTransport()
    first = httpx2.Request("GET", f"{_APIS}/api/a-frame", headers=_SENT)
    given = await recording.handle(transport, first)
    followed = given.headers.get("location") or given.json()["files"][0]["href"]
    await recording.handle(transport, httpx2.Request("GET", followed, headers=_SENT))
    recording.write()

    assert [str(request.url) for request in reached] == [str(first.url), signed]
    assert reached[1].headers["host"] == httpx2.URL(signed).netloc.decode()
    kept = b"".join(file.read_bytes() for file in tmp_path.rglob("*") if file.is_file())
    assert b"x-dfo-principal=<set>" in kept
    secrets = [_REFRESH, _CALLER, _BEARER, "cmw_live", "X-Goog", "5167", _LOCAL]
    assert [secret for secret in secrets if secret.encode() in kept] == []


@pytest.mark.parametrize(
    "reply",
    [
        {"json": {"detail": f"refused {_REFRESH}"}},
        {"json": {"detail": f"refused {_CALLER}"}},
        {"headers": {"location": f"/v2/login/{_BEARER}"}},
        {"content": f"a,b\n1,{_CALLER}\n".encode()},
        {"json": {"href": f"https://files.example/data.csv{_SIGNED}"}},
        {"content": f"https://storage.googleapis.com/b/data.csv{_SIGNED}".encode()},
    ],
    ids=["principal", "caller-principal", "token", "secret-in-csv", "other-host", "link-in-text"],
)
async def test_a_recording_that_would_hold_a_secret_is_not_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: dict[str, Any]
) -> None:
    recording, _ = _recording(monkeypatch, tmp_path, lambda _: httpx2.Response(200, **reply))
    await recording.handle(
        httpx2.AsyncHTTPTransport(), httpx2.Request("GET", f"{_APIS}/api/a-frame", headers=_SENT)
    )

    with pytest.raises(ValueError, match="secret or a signed link") as refused:
        recording.write()

    assert list(tmp_path.iterdir()) == []
    assert not any(secret in str(refused.value) for secret in (_REFRESH, _CALLER, _BEARER, "5167"))


def test_recording_by_pytest_alone_refuses_without_an_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chart_parity_platform, "_SESSION", None)
    monkeypatch.setenv(chart_parity_platform.RECORD_ENV, "1")
    monkeypatch.delenv(chart_parity_platform.APIS_URL_ENV, raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)

    with pytest.raises(pytest.fail.Exception):
        chart_parity_platform.session_platform()
