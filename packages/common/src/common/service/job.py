"""Failure output of the command-line jobs that work on stored user data.

A database error quotes the row it failed on, and a parser's error the text it could
not read, so a job's own output never carries an exception's message, whatever its
class. `job` runs a job's `main` under that rule, and prints of a failure what
`common.service.failure.describe_failure` states.

Under `job`:

- an exception `main` lets through prints its description and the job exits 1, the
  status Python gives an uncaught exception;
- every log record, whichever handler writes it, is rebuilt as it is made
  (`_safe_record`). A message of this repository's loggers keeps its template and the
  arguments that cannot hold stored text; another library's message is left out, since
  it may be formatted already (asyncio puts an exception's `repr` in it). `exc_info`
  becomes a description;
- a warning, an exception in a thread and one Python cannot raise print their class and
  place, since a warning's text can quote a value (pydantic's serialiser does).
"""

from __future__ import annotations

import functools
import logging
import re
import sys
import threading
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from enum import Enum
from typing import Any, TextIO

from common.service.failure import RecordFactory, Shown, describe_failure, headline

type Main = Callable[..., int]

# The attribute `job` leaves on a `main`, holding the job's name.
JOB_NAME = "__job_name__"

# The top-level names of this repository's loggers. A module run with `python -m` logs
# as `__main__`. Their templates are literals, which
# `packages/common/tests/service/test_job.py` checks.
_OWN_LOGGERS = frozenset(
    {"__main__", "analysis_mcp", "common", "data_mcp", "harness", "presentation_mcp"}
)
# An id this platform issues: a short prefix and hex digits.
_ISSUED_ID = re.compile(r"[a-z]{1,8}_[0-9a-f]{6,64}")


def job(name: str) -> Callable[[Main], Main]:
    """Decorates the `main` of the command-line job `name`, so that nothing it prints
    on a failure holds a stored value (module docstring).

    When `main` belongs to the program Python runs, the rule stays in force until the
    process ends, since a task or thread can still fail while the interpreter closes.
    """

    def decorate(main: Main) -> Main:
        @functools.wraps(main)
        def run(argv: Sequence[str] | None = None) -> int:
            if main.__module__ == "__main__":
                _install()
                return _run(name, main, argv)
            with _installed():
                return _run(name, main, argv)

        setattr(run, JOB_NAME, name)
        return run

    return decorate


def _run(name: str, main: Main, argv: Sequence[str] | None) -> int:
    interrupted = False
    try:
        return main(argv)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        interrupted = True
    except BaseException as exc:
        print(f"{name}: failed: {describe_failure(exc)}", file=sys.stderr, flush=True)
    if interrupted:
        # Raised afresh, so that it carries none of the exceptions the first one met.
        raise KeyboardInterrupt
    return 1


# --- logging, warnings and hooks -----------------------------------------------------


def _shown(value: object) -> object:
    """`value` as a log line may print it: itself when it is a number, a date, a
    `Shown` or an id this platform issues, an exception by its class, and anything else by
    its type, a conversation's public id included."""
    if value is None or isinstance(value, int | float | date | Shown):
        return value
    if isinstance(value, Enum):  # A member is a constant of the code.
        return Shown(value.value)
    if isinstance(value, BaseException):
        return headline(value)
    if isinstance(value, str) and _ISSUED_ID.fullmatch(value):
        return Shown(value)
    return Shown(f"<{type(value).__name__}>")


def _message(record: logging.LogRecord) -> str:
    if record.name.partition(".")[0] not in _OWN_LOGGERS or not isinstance(record.msg, str):
        return "message withheld"
    template, args = record.msg, record.args
    if not args:
        return template
    safe = (
        {key: _shown(value) for key, value in args.items()}
        if isinstance(args, Mapping)
        else tuple(_shown(value) for value in args)
    )
    try:
        return template % safe
    except (TypeError, ValueError):  # A number's format given a withheld value.
        return template


def _safe_record(make: RecordFactory) -> RecordFactory:
    """A log record factory over `make` whose records hold no stored value."""

    def record_of(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = make(*args, **kwargs)
        lines = [
            f"{record.levelname} {record.name}: {_message(record)} "
            f"({record.pathname}:{record.lineno} in {record.funcName})"
        ]
        if record.exc_info and record.exc_info[1] is not None:
            lines.append(describe_failure(record.exc_info[1]))
        record.msg, record.args = "\n".join(lines), ()
        record.exc_info = record.exc_text = record.stack_info = None
        return record

    return record_of


def _show_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    print(f"{category.__name__} ({filename}:{lineno})", file=sys.stderr)


def _unraisable(unraisable: Any) -> None:
    if unraisable.exc_value is not None:
        print(f"unraisable: {describe_failure(unraisable.exc_value)}", file=sys.stderr)


def _in_thread(args: Any) -> None:
    if args.exc_value is not None:
        print(f"in a thread: {describe_failure(args.exc_value)}", file=sys.stderr)


def _install() -> None:
    logging.setLogRecordFactory(_safe_record(logging.getLogRecordFactory()))
    warnings.showwarning = _show_warning  # ty: ignore[invalid-assignment]  # the documented hook
    sys.unraisablehook = _unraisable
    threading.excepthook = _in_thread


@contextmanager
def _installed() -> Generator[None]:
    held = (
        logging.getLogRecordFactory(),
        warnings.showwarning,
        sys.unraisablehook,
        threading.excepthook,
    )
    _install()
    try:
        yield
    finally:
        logging.setLogRecordFactory(held[0])
        warnings.showwarning, sys.unraisablehook, threading.excepthook = held[1:]
