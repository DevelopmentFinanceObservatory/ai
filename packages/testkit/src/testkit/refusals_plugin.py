"""The pytest plugin that fails a test for each refused reply, whoever caught the refusal.

Refusals are read after every fixture has ended and after pytest applies an xfail mark, so a refusal
fails a test marked xfail too. A refusal in a task an earlier test left running is told by the test
it lands in.
"""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest

from testkit.refusals import taken_refusals
from testkit.stub_transport import AUDIT_ENV, REPORT_ENV


def _listing() -> list[str]:
    return [
        f"{name} is set: replies outside the dfo-apis contract are served and listed in {file}"
        for name in (REPORT_ENV, AUDIT_ENV)
        if (file := os.environ.get(name))
    ]


def pytest_configure() -> None:
    if os.environ.get("CI") and (listing := _listing()):
        raise pytest.UsageError("; ".join([*listing, "a CI run refuses them"]))


def pytest_report_header() -> list[str]:
    return _listing()


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    for line in _listing():
        terminalreporter.write_line(line, yellow=True)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport() -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.when == "teardown" and (refusals := taken_refusals()):
        told = "\n".join(["replies outside the dfo-apis contract were refused:", *refusals])
        report.longrepr = f"{told}\n{report.longreprtext}".rstrip()
        report.outcome = "failed"
        # pytest reads this attribute as "failed as its xfail mark expects".
        vars(report).pop("wasxfail", None)
    return report
