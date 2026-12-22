"""What a failure may say outside this process.

PostgreSQL quotes the row a statement failed on, asyncpg the argument it could not
encode, and SQLAlchemy adds the statement, so the text of a database error can hold a
person's words. `describe_failure` states a failure without any message: the class of
each exception of its chain, the SQLSTATE and the schema, table, column and constraint a
database error names, and each stack as file, line and function. A `StatedError`, whose
message is fixed text, counts and ids, keeps its message.

The service applies it to the exceptions `quotes_a_row` finds a database error behind,
and leaves every other exception its message:

- `safe_record` rebuilds each log record before any handler sees it
  (`common.service.logging.configure_logging` installs it);
- `error_text` gives the text of an exception that a stored record, a step or another
  exception's message takes in;
- `common.telemetry.uri_redaction.UriRedactingExporter` applies the same rule to a
  span's exception events.

A one-off job applies it to every exception (`common.service.job`).
"""

from __future__ import annotations

import logging
import re
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from types import TracebackType

type RecordFactory = Callable[..., logging.LogRecord]

# The packages whose exceptions quote a row, a bound value or a statement.
DATABASE_PACKAGES = ("asyncpg", "sqlalchemy")
# Text this short quotes nothing, and replacing it would garble a message.
_SHORT = 3
_SQLSTATE = re.compile(r"[0-9A-Z]{5}")
# The names a database error gives, by the attribute asyncpg holds each in.
_NAMES = {
    "schema": "schema_name",
    "table": "table_name",
    "column": "column_name",
    "constraint": "constraint_name",
}


class Shown(str):
    """Text free of stored values. A log argument prints as it under `%s` and `%r` alike,
    and a job's log line keeps it."""

    __slots__ = ()

    def __repr__(self) -> str:
        return str(self)


class StatedError(RuntimeError):
    """An error whose message holds fixed text, names, counts and ids alone, so a job
    prints it. A message built from a stored value, from an answer's body or from
    another exception's text belongs in no `StatedError`."""


def failure_names(exc: BaseException) -> dict[str, str]:
    """The `sqlstate` of the first database error in `exc`'s chain and the `schema`,
    `table`, `column` and `constraint` it names; empty when the chain holds none."""
    for one in _chain(exc):
        if names := _names(one):
            return names
    return {}


def describe_failure(exc: BaseException) -> str:
    """`exc` and the exceptions behind it, in as many lines as they need, with no
    message but a `StatedError`'s."""
    lines: list[str] = []
    for one in _chain(exc):
        lines.append(("caused by " if lines else "") + headline(one))
        lines += _stack(one.__traceback__)
    return "\n".join(lines)


def quotes_a_row(exc: BaseException) -> bool:
    """Whether a database error is `exc` or behind it. One a `from None` hides counts,
    since the exception raised in its place may have taken its text in."""
    return any(_from_the_database(one) for one in _chain(exc, hidden=True))


def error_text(exc: BaseException) -> str:
    """`str(exc)`, or the `headline` of each exception of its chain when a database error
    is behind it."""
    return _headlines(exc) if quotes_a_row(exc) else str(exc)


def _headlines(exc: BaseException) -> str:
    return ", caused by ".join(headline(one) for one in _chain(exc))


def _chain(exc: BaseException, *, hidden: bool = False) -> Iterator[BaseException]:
    """`exc`, the members of a group, and each exception behind them, once each, as a
    traceback would show them; with `hidden`, those it leaves out too."""
    seen: set[int] = set()
    waiting = [exc]
    while waiting:
        one = waiting.pop(0)
        if id(one) in seen:
            continue
        seen.add(id(one))
        yield one
        if isinstance(one, BaseExceptionGroup):
            waiting += one.exceptions
        if one.__cause__ is not None:
            waiting.append(one.__cause__)
        if one.__context__ is not None and (hidden or not one.__suppress_context__):
            waiting.append(one.__context__)


def _names(exc: BaseException) -> dict[str, str]:
    sqlstate = getattr(exc, "sqlstate", None)
    if not isinstance(sqlstate, str) or not _SQLSTATE.fullmatch(sqlstate):
        return {}
    found = {"sqlstate": sqlstate}
    for label, attribute in _NAMES.items():
        if isinstance(name := getattr(exc, attribute, None), str):
            found[label] = name
    return found


def headline(exc: BaseException) -> Shown:
    """The class of `exc`, the names a database error gives, and a `StatedError`'s message."""
    kind = type(exc)
    line = f"{kind.__module__}.{kind.__qualname__}".removeprefix("builtins.")
    if names := _names(exc):
        line += " (" + ", ".join(f"{_label(key)} {value}" for key, value in names.items()) + ")"
    if isinstance(exc, StatedError):
        line += f": {exc}"
    return Shown(line)


def _label(key: str) -> str:
    return "SQLSTATE" if key == "sqlstate" else key


def _stack(tb: TracebackType | None) -> list[str]:
    return [
        f"  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
        for frame, line in traceback.walk_tb(tb)
    ]


def _from_the_database(exc: BaseException) -> bool:
    return any(kind.__module__.partition(".")[0] in DATABASE_PACKAGES for kind in type(exc).__mro__)


# --- the service's log ---------------------------------------------------------------


class DatabaseFailure(StatedError):  # noqa: N818 -- stands in for an error, and is never raised
    """What a log record carries in place of an exception with a database error behind
    it. The message is that exception's `describe_failure`."""


def safe_record(make: RecordFactory) -> RecordFactory:
    """A log record factory over `make` whose records hold no database error's text.

    An exception with one behind it becomes its `error_text` in the arguments
    and a `DatabaseFailure` in `exc_info`, and its text leaves the message, where asyncio puts
    a failed task's `repr`. The text of the exception being handled leaves the message
    too, and a malformed call prints its template, since `logging` would report it with
    that exception's traceback. Working on the record covers every handler, fastmcp's own
    included, which this service's formatter never reaches. Returns `make` when it is
    such a factory already."""
    if hasattr(make, "__safe_record__"):
        return make

    def record_of(*args: object, **kwargs: object) -> logging.LogRecord:
        record = make(*args, **kwargs)
        if isinstance(record.msg, BaseException):
            record.msg = _argument(record.msg)
        if isinstance(record.args, Mapping):
            record.args = {key: _argument(value) for key, value in record.args.items()}
        elif record.args:
            record.args = tuple(_argument(value) for value in record.args)
        raised = record.exc_info[1] if record.exc_info else None
        handled = sys.exception()
        if handled is not None and quotes_a_row(handled):
            _drop_text(record, handled)
        if raised is not None and quotes_a_row(raised):
            _drop_text(record, raised)
            stated = DatabaseFailure(describe_failure(raised))
            record.exc_info = (DatabaseFailure, stated, None)
        return record

    setattr(record_of, "__safe_record__", True)  # noqa: B010 -- a function declares no attribute
    return record_of


def _drop_text(record: logging.LogRecord, raised: BaseException) -> None:
    """Replace the text of `raised` and of each exception behind it in `record`'s message."""
    try:
        message = record.getMessage()
    except (TypeError, ValueError):  # A malformed log call must not raise in its caller.
        message = str(record.msg)
    for one in _chain(raised, hidden=True):
        for text in (repr(one), str(one)):
            if len(text) > _SHORT:
                message = message.replace(text, headline(one))
    record.msg, record.args = message, ()


def _argument(value: object) -> object:
    if isinstance(value, BaseException) and quotes_a_row(value):
        return Shown(_headlines(value))
    return value
