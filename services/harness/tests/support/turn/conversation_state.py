from __future__ import annotations

from sqlalchemy.exc import DBAPIError, OperationalError


def driver_error(wrapper: DBAPIError, orig: BaseException) -> DBAPIError:
    wrapper.__cause__ = orig
    return wrapper


def connection_reset(statement: str) -> DBAPIError:
    reset = ConnectionResetError("connection reset")
    return driver_error(OperationalError(statement, {}, reset), reset)
