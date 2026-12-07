"""Driver-error builders for the conversation-state tests."""

from __future__ import annotations

from sqlalchemy.exc import DBAPIError, OperationalError


def driver_error(wrapper: DBAPIError, orig: BaseException) -> DBAPIError:
    """`wrapper` raised from `orig`, as SQLAlchemy raises a driver's error."""
    wrapper.__cause__ = orig
    return wrapper


def connection_reset(statement: str) -> DBAPIError:
    """The error SQLAlchemy raises when the connection resets under
    `statement`."""
    reset = ConnectionResetError("connection reset")
    return driver_error(OperationalError(statement, {}, reset), reset)
