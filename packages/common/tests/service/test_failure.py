"""The service's log and traces carry no text of a database error."""

from __future__ import annotations

import asyncio
import gc
import logging
from collections.abc import Callable, Iterator

import asyncpg
import common.service.logging as common_logging
import pytest
from common.service.failure import error_text
from common.service.logging import configure_logging
from common.telemetry.uri_redaction import UriRedactingExporter
from fastmcp.utilities.logging import get_logger
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.exc import IntegrityError

MARKER = "why did the clinic close"
logger = logging.getLogger("harness.some_module")


def _row_error() -> asyncpg.PostgresError:
    """A unique violation built as the driver builds it from the server's message."""
    return asyncpg.PostgresError.new(
        {
            "S": "ERROR",
            "C": "23505",
            "M": f"duplicate key value {MARKER}",
            "D": f"Key (email)=({MARKER}) already exists.",
            "s": "public",
            "t": "kept",
            "n": "kept_email",
        }
    )


def _alone() -> None:
    raise _row_error()


def _as_a_cause() -> None:
    try:
        _alone()
    except asyncpg.PostgresError as exc:
        raise RuntimeError(f"the write failed: {exc}") from exc


def _hidden() -> None:
    try:
        _alone()
    except asyncpg.PostgresError as exc:
        raise RuntimeError(f"the write failed: {exc}") from None


def _through_sqlalchemy() -> None:
    row = _row_error()
    raise IntegrityError(f"INSERT INTO kept VALUES ('{MARKER}')", None, row) from row


def _in_a_group() -> None:
    raise ExceptionGroup("writes failed", [_row_error()])


RAISED = [_alone, _as_a_cause, _hidden, _through_sqlalchemy, _in_a_group]


@pytest.fixture(params=["json", "text"])
def service_log(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], None]]:
    """Sets the service's logging up, for the test to call, since pytest gives the setup
    and the call of a test a stream each. Undone afterwards."""
    root, factory = logging.root, logging.getLogRecordFactory()
    handlers, level = root.handlers[:], root.level
    monkeypatch.setenv("LOG_FORMAT", request.param)
    monkeypatch.setattr(common_logging, "configured", False)
    yield configure_logging
    root.handlers, root.level = handlers, level
    logging.setLogRecordFactory(factory)


@pytest.mark.parametrize("fail", RAISED)
@pytest.mark.parametrize("log", [logger, get_logger("server")], ids=["own", "fastmcp"])
def test_a_logged_database_error_keeps_its_names_and_loses_its_text(
    service_log: Callable[[], None],
    fail: Callable[[], None],
    log: logging.Logger,
    capsys: pytest.CaptureFixture[str],
) -> None:
    service_log()
    try:
        fail()
    except Exception as exc:
        log.error("turn %d failed: %s %r", 7, exc, exc, exc_info=True)
        log.error(f"turn 8 failed: {exc}", exc_info=True)
        log.error(f"turn 9 failed: {exc}")
        log.error("turn 10 failed: %d", "malformed")

    printed = capsys.readouterr().err
    assert "turn 7 failed" in printed
    assert "turn 10 failed" in printed
    assert "Logging error" not in printed
    assert "RuntimeError" in printed if fail is _hidden else "23505" in printed
    assert MARKER not in " ".join(printed.split())


def test_a_task_nobody_awaited_logs_no_row(
    service_log: Callable[[], None], capsys: pytest.CaptureFixture[str]
) -> None:
    service_log()

    async def leaves_it() -> None:
        async def fails() -> None:
            _alone()

        await asyncio.wait([asyncio.ensure_future(fails())])

    asyncio.run(leaves_it())
    gc.collect()

    printed = capsys.readouterr().err
    assert "Task exception was never retrieved" in printed
    assert MARKER not in printed


def test_any_other_exception_keeps_its_message(
    service_log: Callable[[], None], capsys: pytest.CaptureFixture[str]
) -> None:
    service_log()
    try:
        raise ValueError("the upstream answered 502")
    except ValueError as exc:
        logger.exception("read failed: %s", exc)

    assert capsys.readouterr().err.count("the upstream answered 502") >= 2


@pytest.mark.parametrize("fail", RAISED[:3])
def test_error_text_names_the_classes_and_no_row(fail: Callable[[], None]) -> None:
    with pytest.raises(Exception) as raised:
        fail()

    assert MARKER not in error_text(raised.value)
    assert error_text(ValueError("plain")) == "plain"


@pytest.mark.parametrize("fail", [_alone, _as_a_cause, _through_sqlalchemy, _in_a_group])
def test_an_exported_span_holds_no_row(fail: Callable[[], None]) -> None:
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(UriRedactingExporter(exported)))
    tracer = provider.get_tracer("test")

    with pytest.raises(Exception), tracer.start_as_current_span("write"):  # noqa: B017
        fail()
    with pytest.raises(ValueError, match="plain"), tracer.start_as_current_span("read"):
        raise ValueError("plain")

    write, read = exported.get_finished_spans()
    assert MARKER not in write.to_json()
    assert write.events[0].attributes is not None
    assert "exception.type" in write.events[0].attributes
    assert "plain" in read.to_json()
