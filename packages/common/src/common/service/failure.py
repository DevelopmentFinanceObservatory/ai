"""What a one-off job prints of a failure, which quotes no exception's message.

Only a `StatedError` keeps its message, since any other can quote a stored value.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Iterator, Mapping
from types import TracebackType

_SQLSTATE = re.compile(r"[0-9A-Z]{5}")
_NAMES = {
    "schema": "schema_name",
    "table": "table_name",
    "column": "column_name",
    "constraint": "constraint_name",
}


class Shown(str):
    """Text free of stored values, which a job's log line keeps."""

    __slots__ = ()

    def __repr__(self) -> str:
        return str(self)


class StatedError(RuntimeError):
    """Its message is printed, so it contains no stored value, answer body or other exception's
    text.
    """


def failure_names(exc: BaseException) -> dict[str, str]:
    """Empty when `exc`'s chain has no database error."""
    for one in _chain(exc):
        if names := _names(one):
            return names
    return {}


def describe_failure(exc: BaseException) -> str:
    lines: list[str] = []
    for one in _chain(exc):
        lines.append(("caused by " if lines else "") + headline(one))
        lines += _stack(one.__traceback__)
    return "\n".join(lines)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """Once each, as a traceback would show them, members of a group included."""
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
        if one.__context__ is not None and not one.__suppress_context__:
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
    kind = type(exc)
    line = f"{kind.__module__}.{kind.__qualname__}".removeprefix("builtins.")
    if names := _names(exc):
        line += f" ({stated_names(names)})"
    if isinstance(exc, StatedError):
        line += f": {exc}"
    return Shown(line)


def stated_names(names: Mapping[str, str]) -> str:
    """Such as `SQLSTATE 23505, table kept`."""
    return ", ".join(
        f"{'SQLSTATE' if key == 'sqlstate' else key} {value}" for key, value in names.items()
    )


def _stack(tb: TracebackType | None) -> list[str]:
    return [
        f"  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
        for frame, line in traceback.walk_tb(tb)
    ]
