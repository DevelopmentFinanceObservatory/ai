"""Failure output of the command-line jobs that work on stored user data.

A database error quotes the row it failed on, and a parser's error the text it could not read, so a
job's output never includes an exception's message. Log records are rebuilt as they are made:
another library's message is left out, since it may be formatted already. Warnings print their class
and place, since a warning's text can quote a value.
"""

from __future__ import annotations

import functools
import logging
import sys
import threading
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from enum import Enum
from typing import Any, TextIO

from common.service.failure import Shown, describe_failure, headline

type Main = Callable[..., int]
type RecordFactory = Callable[..., logging.LogRecord]

JOB_NAME = "__job_name__"

# The templates of these loggers are literals. A module run with `python -m` logs as `__main__`.
_OWN_LOGGERS = frozenset(
    {"__main__", "analysis_mcp", "common", "data_mcp", "harness", "presentation_mcp"}
)


def job(name: str) -> Callable[[Main], Main]:
    """Nothing the decorated `main` prints on a failure contains a stored value.

    When `main` belongs to the program Python runs, the rule stays in force until the process ends,
    since a task or thread can still fail while the interpreter closes.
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
        # Raised afresh, so that it has none of the exceptions the first one met.
        raise KeyboardInterrupt
    return 1


def _shown(value: object) -> object:
    """A conversation's public id is withheld too."""
    if value is None or isinstance(value, int | float | date | Shown):
        return value
    if isinstance(value, Enum):  # A member is a constant of the code.
        return Shown(value.value)
    if isinstance(value, BaseException):
        return headline(value)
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
    except Exception:  # A number's format given a withheld value, or a key `args` lacks.
        return template


def _safe_record(make: RecordFactory) -> RecordFactory:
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
