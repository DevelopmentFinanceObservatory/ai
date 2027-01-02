"""The one encoder for a json or jsonb SQL parameter."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from harness.pipeline.execution.ledger import NonFiniteJsonError


def to_json_param(value: Any) -> str:
    """`value` as JSON text for a `CAST(... AS jsonb)` parameter.

    Raises `NonFiniteJsonError` for NaN or an infinity, which Postgres refuses in a json column.
    """
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError as exc:
        if "Out of range float" in str(exc):
            raise NonFiniteJsonError(
                "a non-finite float reached a JSON column; the value holding it is a defect"
            ) from exc
        raise


def json_or_none(value: Any, *, logger: logging.Logger, failure: Callable[[], str]) -> str | None:
    """`value` as JSON text, or `None`, logged at error, when JSON cannot encode it. For a
    best-effort row whose write goes on without the value.
    """
    try:
        return to_json_param(value)
    except (TypeError, ValueError):
        logger.exception("%s", failure())
        return None
