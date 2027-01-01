"""`_reset_materialisation_store` is autouse because every service's tests share this pytest
process, so a store set here would leak into them.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest
from common.materialisation.stores.holder import set_store
from common.telemetry import tracing as telemetry
from langfuse._client.resource_manager import LangfuseResourceManager
from opentelemetry import trace
from opentelemetry.util._once import Once


@pytest.fixture(autouse=True)
async def _reset_materialisation_store() -> Any:
    yield
    set_store(None)


@pytest.fixture
def isolated_telemetry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """OpenTelemetry allows one global tracer provider per process, and the root `conftest.py`
    installs the shared one at import, so the provider and its set-once latch are saved and put
    back.
    """
    for var in (
        *telemetry._LANGFUSE_ENV_VARS,
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        telemetry._CAPTURE_MESSAGE_CONTENT_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    saved_provider = trace._TRACER_PROVIDER
    saved_once = trace._TRACER_PROVIDER_SET_ONCE
    trace._TRACER_PROVIDER = None
    trace._TRACER_PROVIDER_SET_ONCE = Once()
    telemetry._configured = False
    telemetry._backend = None
    telemetry._event_failure_warned = False
    try:
        yield
    finally:
        LangfuseResourceManager.reset()
        # `init_telemetry` sets this variable when it was unset, which `monkeypatch` does not
        # record. `monkeypatch` restores a value it removed above.
        os.environ.pop(telemetry._CAPTURE_MESSAGE_CONTENT_VAR, None)
        trace._TRACER_PROVIDER = saved_provider
        trace._TRACER_PROVIDER_SET_ONCE = saved_once
        telemetry._configured = False
        telemetry._backend = None
        telemetry._event_failure_warned = False
