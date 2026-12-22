"""`testkit.refusals_plugin` fails the test each refused reply falls in, and tells a run that
lists refusals apart from one that enforces them."""

from __future__ import annotations

import pytest
from testkit.stub_transport import AUDIT_ENV, REPORT_ENV

pytest_plugins = ["pytester"]

_PLUGIN = ("-p", "testkit.refusals_plugin", "-p", "no:cacheprovider", "-p", "no:randomly")
_SWALLOWED = """
import contextlib
import pytest
from testkit.refusals import refuse

def swallow(refusal):
    with contextlib.suppress(AssertionError):
        refuse(refusal)
"""


@pytest.fixture(autouse=True)
def _no_mode_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CI", REPORT_ENV, AUDIT_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("planted", "outcomes"),
    [
        ("def test_planted():\n    swallow('GET /a 200')\n", {"passed": 1, "errors": 1}),
        (
            "@pytest.mark.xfail(reason='a known gap')\n"
            "def test_planted():\n    swallow('GET /a 200')\n    assert False\n",
            {"xfailed": 1, "errors": 1},
        ),
        (
            "@pytest.fixture\n"
            "def held():\n    yield\n    refuse('GET /a 200')\n"
            "@pytest.mark.xfail(reason='a known gap')\n"
            "def test_planted(held):\n    assert False\n",
            {"xfailed": 1, "errors": 1},
        ),
        (
            "@pytest.fixture(scope='session')\n"
            "def held():\n    yield\n    swallow('GET /a 200')\n"
            "def test_planted(held):\n    pass\n",
            {"passed": 1, "errors": 1},
        ),
        ("def test_planted():\n    pass\n", {"passed": 1}),
    ],
    ids=["swallowed", "xfailed", "xfailed-as-it-is-torn-down", "as-the-session-ends", "none"],
)
def test_a_swallowed_refusal_fails_the_run(
    pytester: pytest.Pytester, planted: str, outcomes: dict[str, int]
) -> None:
    pytester.makepyfile(_SWALLOWED + planted)
    run = pytester.runpytest_inprocess(*_PLUGIN)
    run.assert_outcomes(**outcomes)
    refused = "errors" in outcomes
    assert run.ret == (pytest.ExitCode.TESTS_FAILED if refused else pytest.ExitCode.OK)
    assert ("GET /a 200" in run.stdout.str()) is refused


@pytest.mark.parametrize("mode", [REPORT_ENV, AUDIT_ENV])
def test_a_run_that_lists_refusals_says_so_and_does_not_start_in_ci(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    pytester.makepyfile("def test_planted():\n    pass\n")
    monkeypatch.setenv(mode, "listed.jsonl")
    run = pytester.runpytest_inprocess(*_PLUGIN)
    told = [line for line in run.outlines if line.startswith(f"{mode} is set")]
    assert (run.ret, len(told)) == (pytest.ExitCode.OK, 2)

    monkeypatch.setenv("CI", "true")
    assert pytester.runpytest_inprocess(*_PLUGIN).ret == pytest.ExitCode.USAGE_ERROR
