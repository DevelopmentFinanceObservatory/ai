"""The chart parity recorder writes to the origin it records from, so it takes none for granted."""

from __future__ import annotations

import urllib.request

import pytest

from .support.cards import chart_parity_platform, record_chart_parity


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


def test_recording_by_pytest_alone_refuses_without_an_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chart_parity_platform, "_SESSION", None)
    monkeypatch.setenv(chart_parity_platform.RECORD_ENV, "1")
    monkeypatch.delenv(chart_parity_platform.APIS_URL_ENV, raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)

    with pytest.raises(pytest.fail.Exception):
        chart_parity_platform.session_platform()
