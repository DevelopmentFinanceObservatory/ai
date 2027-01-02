"""Structured logging for every dfo-ai service, as JSON on Cloud Run and text elsewhere.

`LOG_FORMAT` (`json` or `text`) overrides the choice. A record's `extra={JSON_FIELDS: {...}}`
becomes top-level members of its JSON entry, and text output leaves them out.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping

JSON_FIELDS = "json_fields"

UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
_TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"

# https://cloud.google.com/logging/docs/reference/v2/rest/v2/LogEntry#LogSeverity
_LEVEL_TO_SEVERITY: dict[str, str] = {
    "CRITICAL": "CRITICAL",
    "FATAL": "CRITICAL",
    "ERROR": "ERROR",
    "WARNING": "WARNING",
    "WARN": "WARNING",
    "INFO": "INFO",
    "DEBUG": "DEBUG",
    "NOTSET": "DEFAULT",
}

configured = False


def _str_keys(value: object) -> object:
    """At any depth, since `json.dumps` refuses some keys."""
    if isinstance(value, Mapping):
        return {str(k): _str_keys(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_str_keys(v) for v in value]
    return value


class _CloudRunFormatter(logging.Formatter):
    """Keeps a traceback in the one `message` field, since Cloud Logging splits multi-line text.

    The formatter's keys win over a record's `JSON_FIELDS`, and fields that contain a cycle are left
    out.
    """

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        stack_trace: str | None = None
        if record.exc_info and record.exc_info[0]:
            stack_trace = self.formatException(record.exc_info)
            message = f"{message}\n{stack_trace}"

        own: dict[str, object] = {
            "severity": _LEVEL_TO_SEVERITY.get(record.levelname, "DEFAULT"),
            "message": message,
            "logger": record.name,
        }
        if stack_trace is not None:
            own["stack_trace"] = stack_trace
        fields = getattr(record, JSON_FIELDS, None)
        if isinstance(fields, Mapping):
            try:
                entry = {str(k): _str_keys(v) for k, v in fields.items()} | own
                return json.dumps(entry, default=str)
            except (RecursionError, ValueError):
                # A cycle: `_str_keys` recurses without end, or `json.dumps` refuses it.
                pass
        return json.dumps(own, default=str)


def _use_json() -> bool:
    override = os.getenv("LOG_FORMAT", "").strip().lower()
    if override == "json":
        return True
    if override == "text":
        return False
    return bool(os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB"))


def configure_logging(*, level: int = logging.INFO) -> None:
    """Idempotent."""
    global configured  # noqa: PLW0603 -- deliberate idempotent-init flag
    if configured:
        return
    configured = True

    handler = logging.StreamHandler()
    handler.setFormatter(_CloudRunFormatter() if _use_json() else logging.Formatter(_TEXT_FORMAT))

    root = logging.root
    root.handlers = [handler]
    root.setLevel(level)

    # uvicorn installs handlers with `propagate=False`, which would split a startup traceback.
    for name in UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True

    # OpenTelemetry logs noisy "Failed to detach context" errors on Python 3.11 and later.
    logging.getLogger("opentelemetry.context").setLevel(logging.CRITICAL)
