"""`common.service.job` prints no stored value, whatever a job fails on."""

from __future__ import annotations

import ast
import asyncio
import gc
import json
import logging
import threading
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from common.service.failure import StatedError
from common.service.job import job
from pydantic import BaseModel

MARKER = "Why did Alice's clinic close?"
REPOSITORY = Path(__file__).parents[4]
SOURCES = sorted(
    path for root in ("packages", "services") for path in REPOSITORY.glob(f"{root}/*/src/**/*.py")
)
LOG_CALLS = {"debug", "info", "warning", "error", "exception", "critical"}

own = logging.getLogger("harness.some_job")


class _Row(BaseModel):
    turns: int


def _json() -> None:
    json.loads(f'{{"q": "{MARKER}"')


def _key() -> None:
    {}[MARKER]


def _pydantic() -> None:
    _Row.model_validate({"turns": MARKER})


def _chained() -> None:
    try:
        _key()
    except KeyError as exc:
        raise ValueError(f"cannot read {exc}") from exc


def _grouped() -> None:
    raise ExceptionGroup(MARKER, [ValueError(MARKER)])


def _noted() -> None:
    error = ValueError("unreadable")
    error.add_note(MARKER)
    raise error


def _logged_argument() -> None:
    own.warning("conversation %d failed on %s: %r", 7, MARKER, ValueError(MARKER))


def _logged_malformed() -> None:
    own.warning("conversation %(id)d of %(owner)s failed", {"owner": MARKER})


def _logged_traceback() -> None:
    try:
        _json()
    except ValueError:
        own.warning("conversation %d failed", 7, exc_info=True)


def _logged_by_a_library() -> None:
    logging.getLogger("somelibrary").error(f"bad row {MARKER}")


def _logged_exception_as_message() -> None:
    own.error(ValueError(MARKER))


def _never_retrieved() -> None:
    async def fails() -> None:
        raise ValueError(MARKER)

    async def leaves_it() -> None:
        task = asyncio.ensure_future(fails())
        await asyncio.wait([task])

    asyncio.run(leaves_it())
    gc.collect()


def _in_a_thread() -> None:
    thread = threading.Thread(target=_json)
    thread.start()
    thread.join()


def _warned() -> None:
    warnings.warn(f"input_value={MARKER}", UserWarning, stacklevel=1)


@pytest.mark.parametrize(
    ("fail", "status", "stated"),
    [
        (_json, 1, "json.decoder.JSONDecodeError"),
        (_key, 1, "KeyError"),
        (_pydantic, 1, "ValidationError"),
        (_chained, 1, "caused by KeyError"),
        (_grouped, 1, "caused by ValueError"),
        (_noted, 1, "ValueError"),
        (_logged_argument, 0, "conversation 7 failed on <str>: ValueError"),
        (_logged_malformed, 0, "conversation %(id)d of %(owner)s failed"),
        (_logged_traceback, 0, "conversation 7 failed"),
        (_logged_by_a_library, 0, "ERROR somelibrary: message withheld"),
        (_logged_exception_as_message, 0, "message withheld"),
        (_never_retrieved, 0, "ERROR asyncio: message withheld"),
        (_in_a_thread, 0, "in a thread: json.decoder.JSONDecodeError"),
        (_warned, 0, "UserWarning"),
    ],
)
def test_a_failure_prints_its_class_and_place_and_no_value(
    fail: Callable[[], None],
    status: int,
    stated: str,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    @job("some_job")
    def main(argv: Sequence[str] | None = None) -> int:
        fail()
        return 0

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        assert main(None) == status

    printed = "".join(capsys.readouterr()) + caplog.text
    assert stated in printed
    assert f"{Path(__file__).name}:" in printed or "asyncio" in stated
    assert MARKER not in printed


def test_a_stated_error_prints_its_message(capsys: pytest.CaptureFixture[str]) -> None:
    @job("some_job")
    def main(argv: Sequence[str] | None = None) -> int:
        raise StatedError("3 days read short")

    assert main(None) == 1
    assert "3 days read short" in capsys.readouterr().err


def test_an_interrupt_carries_no_earlier_exception() -> None:
    @job("some_job")
    def main(argv: Sequence[str] | None = None) -> int:
        try:
            _key()
        except KeyError:
            raise KeyboardInterrupt from None
        return 0

    with pytest.raises(KeyboardInterrupt) as interrupt:
        main(None)

    assert interrupt.value.__context__ is None


def test_every_log_template_is_a_literal() -> None:
    """A job prints the template of this repository's log calls, so no call formats a
    value into it: a template is a string literal, or a name bound to one."""
    calls, formatted = 0, []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in LOG_CALLS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"logger", "log", "_log", "_logger"}
                and node.args
            ):
                continue
            calls += 1
            template = node.args[0]
            literal = isinstance(template, ast.Constant) or (
                isinstance(template, ast.Name) and template.id.isupper()
            )
            if not literal:
                formatted.append(f"{path.relative_to(REPOSITORY)}:{node.lineno}")
    assert calls > 100
    # The servers' start line, which no job reaches, and a template of fixed nouns and formats.
    assert [one.partition(":")[0] for one in formatted] == [
        "packages/common/src/common/mcp/bootstrap.py",
        "services/harness/src/harness/plan/terms/records.py",
    ]
