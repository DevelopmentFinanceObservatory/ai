"""What a database error says once it leaves the database layer.

PostgreSQL quotes the row a statement failed on, asyncpg the argument it could not
encode, and SQLAlchemy the statement, so the text of a database error can hold a person's
words. `withhold_text` takes that text out of the exception itself, so no log, span,
stored record or answer that renders it later needs a rule of its own. It keeps the
classes, the SQLSTATE and the schema, table, column and constraint names, `orig`, the
chain and the stack.

It runs at the two ways out of the layer:

- every engine `harness.db.engine` builds calls it from SQLAlchemy's `handle_error`
  event, before the error is raised;
- `driver_connection` calls it on what leaves a block that uses asyncpg directly, which
  that event does not see. A block that catches a driver's error itself passes it to
  `own_refusal` or prints it by `common.service.failure.describe_failure`.

An error raised while a connection is dialled keeps its text, which names a host, role,
database or instance and holds no row. The Cloud SQL Connector's also holds the request it
sent, access token included, which `harness.db.engine` keeps out of its `repr`. Its
`args` still hold it, so nothing may print them.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from common.service.failure import failure_names, stated_names
from sqlalchemy.engine import ExceptionContext
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncConnection

_PACKAGES = ("asyncpg", "sqlalchemy")
# The attributes of a database error that hold no text of a row or a statement.
_KEPT = frozenset(
    {
        *("sqlstate", "pgcode", "severity", "severity_en"),
        *("schema_name", "table_name", "column_name", "constraint_name", "data_type_name"),
        *("server_source_filename", "server_source_line", "server_source_function"),
        *("orig", "code", "connection_invalidated", "hide_parameters", "ismulti"),
    }
)
# What `DFA02` says, whose own message names conversations by their public ids, which open
# a guest's conversation.
_UNCLEARED_SESSIONS = (
    "ledger session(s) in ADK's `sessions` are neither imported nor kept as of their last ADK "
    "write. deploy/README.md's DFA02 entry gives the query that lists them and the step for each."
)


@asynccontextmanager
async def driver_connection(connection: AsyncConnection) -> AsyncGenerator[Any]:
    """The asyncpg connection under `connection`. A database error that leaves the block
    has its text withheld."""
    driver = (await connection.get_raw_connection()).driver_connection
    assert driver is not None
    try:
        yield driver
    except BaseException as exc:
        withhold_text(exc)
        raise


def withhold_on_error(context: ExceptionContext) -> None:
    """The `handle_error` listener of the harness's engines. `sqlalchemy_exception` is
    `None` for an exception SQLAlchemy raises as it is, such as a timeout."""
    withhold_text(context.sqlalchemy_exception or context.original_exception)


def own_refusal(exc: BaseException) -> tuple[str, str] | None:
    """The SQLSTATE and message of a refusal the harness's own SQL raises, `None` for any
    other error. PostgreSQL raises no SQLSTATE beginning `DFA`, and each `RAISE` that does
    writes fixed text, counts and object names, `DFA02` apart (`withhold_text`)."""
    if not (sqlstate := _own_sqlstate(exc)):
        return None
    withhold_text(exc)
    return sqlstate, str(exc)


def _own_sqlstate(exc: BaseException) -> str:
    """The SQLSTATE of a refusal the harness's own SQL raised, else an empty string."""
    sqlstate = getattr(exc, "sqlstate", None) or ""
    own = isinstance(exc, asyncpg.PostgresError) and sqlstate.startswith("DFA")
    return sqlstate if own else ""


def withhold_text(exc: BaseException) -> None:
    """Take the text out of each database error in `exc`'s chain, and out of each
    exception one was raised from, such as the encoder's. An exception raised from a
    database error, or while one was handled, keeps its own. The text is replaced in
    `args`, so an exception whose `str` reads something else, such as an `OSError` or
    pydantic's `ValidationError`, keeps it. asyncpg raises no error that quotes a value
    from either."""
    seen: set[int] = set()
    waiting = [(exc, False)]
    while waiting:
        one, under_one = waiting.pop()
        if id(one) in seen:
            continue
        seen.add(id(one))
        withheld = under_one or _from_the_database(one)
        # The driver's error before the error that wraps it, whose text names the same.
        behind = [one.__cause__, getattr(one, "orig", None) if withheld else None]
        waiting += [(each, withheld) for each in behind if isinstance(each, BaseException)]
        if one.__context__ is not None and one.__context__ is not one.__cause__:
            waiting.append((one.__context__, False))
        if isinstance(one, BaseExceptionGroup):
            waiting += [(each, False) for each in one.exceptions]
        if withheld:
            _withhold(one)


def _from_the_database(exc: BaseException) -> bool:
    return any(kind.__module__.partition(".")[0] in _PACKAGES for kind in type(exc).__mro__)


def _withhold(exc: BaseException) -> None:
    text = _text(exc)
    for name in vars(exc).keys() - _KEPT:
        if name == "__notes__":
            del exc.__notes__
        else:
            setattr(exc, name, None)
    if isinstance(exc, StatementError):
        exc.detail = []  # `str` iterates it.
    if isinstance(exc, UnicodeEncodeError):  # `str` reads these and not `args`.
        exc.object, exc.reason = "", text
    exc.args = (text,)


def _text(exc: BaseException) -> str:
    if own := _own_sqlstate(exc):
        if own != "DFA02":
            return str(exc.args[0])
        count = re.match(r"\d+ ", str(exc.args[0]))
        return f"{count[0] if count else ''}{_UNCLEARED_SESSIONS}"
    names: dict[str, str] = {}
    one: BaseException | None = exc
    while one is not None:  # Down to the driver's error, which holds every name.
        names |= failure_names(one)
        # `orig` is not yet the cause when `handle_error` runs.
        one = getattr(one, "orig", None) or one.__cause__
    stated = stated_names(names)
    return f"{stated}{'; ' if stated else ''}message withheld, since it can quote a stored value"
