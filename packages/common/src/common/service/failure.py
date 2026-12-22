"""What a one-off job prints of a failure (`common.service.job`).

`describe_failure` states a failure without any message: the class of each exception of
its chain, the SQLSTATE and the schema, table, column and constraint a database error
names, and each stack as file, line and function. A `StatedError`, whose message is fixed
text, counts and ids, keeps its message.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Iterator, Mapping
from types import TracebackType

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


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """`exc`, the members of a group, and each exception behind them, once each, as a
    traceback would show them."""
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
    """The class of `exc`, the names a database error gives, and a `StatedError`'s message."""
    kind = type(exc)
    line = f"{kind.__module__}.{kind.__qualname__}".removeprefix("builtins.")
    if names := _names(exc):
        line += f" ({stated_names(names)})"
    if isinstance(exc, StatedError):
        line += f": {exc}"
    return Shown(line)


def stated_names(names: Mapping[str, str]) -> str:
    """`names`, as `failure_names` gives them, in one line: `SQLSTATE 23505, table kept`."""
    return ", ".join(
        f"{'SQLSTATE' if key == 'sqlstate' else key} {value}" for key, value in names.items()
    )


def _stack(tb: TracebackType | None) -> list[str]:
    return [
        f"  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
        for frame, line in traceback.walk_tb(tb)
    ]
