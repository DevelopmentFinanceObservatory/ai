"""Workspace-wide pytest configuration, which applies to every member's suite.

`PYTEST_SHARD=i/n` (1 <= i <= n) keeps the item at 0-based position k when `k % n == i - 1`. The
slice is taken after `-m`, `-k` and `--deselect`, so the n shards of one selection are disjoint and
together cover it.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Generator
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest
from common.materialisation.records.record_lookup import record_lookup_held, reset_record_lookup
from common.service import auth as mcp_auth
from common.service.lifecycle import LIFECYCLE
from common.service.row_budget import set_row_budget
from common.service.settings import reset_settings
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.apis_clients import replies_held

pytest_plugins = ["testkit.native", "testkit.postgres", "testkit.refusals_plugin"]

# presentation-mcp's `Settings` has no default for it. Set before any test reads the settings.
os.environ.setdefault("LIVE_REFRESH_PRINCIPAL", "deletion-check-refresh")
# A developer's own service account would have the suites ask Google for tokens.
os.environ.pop("APIS_SERVICE_ACCOUNT", None)
os.environ.setdefault("PRESENTATION_PUBLIC_URL", "http://localhost:8080/mcp/presentation")

# No suite runs a real platform. With the default, true, presentation-mcp retries an unreachable
# platform for 90 s and then fails startup.
os.environ.setdefault("PRESENTATION_RELEASE_REQUIRED", "false")

# Most servers the suites start never draw a chart, so none imports the renderer at start.
os.environ.setdefault("CHART_WORKER_WARM", "false")

# OpenTelemetry permits one global TracerProvider per process and ignores any later one, so every
# span test of every package shares this one.
_SPAN_EXPORTER = InMemorySpanExporter()
_SPAN_PROVIDER = TracerProvider()
_SPAN_PROVIDER.add_span_processor(SimpleSpanProcessor(_SPAN_EXPORTER))
trace.set_tracer_provider(_SPAN_PROVIDER)


_SHARD_KEY: pytest.StashKey[tuple[int, int]] = pytest.StashKey()


def pytest_configure(config: pytest.Config) -> None:
    raw = os.environ.get("PYTEST_SHARD")
    if raw is None:
        return
    index, sep, count = raw.partition("/")
    if not (
        sep and index.isascii() and index.isdecimal() and count.isascii() and count.isdecimal()
    ):
        raise pytest.UsageError(f"PYTEST_SHARD={raw!r}: expected i/n with integers")
    i, n = int(index), int(count)
    if not 1 <= i <= n:
        raise pytest.UsageError(f"PYTEST_SHARD={raw!r}: need 1 <= i <= n")
    config.stash[_SHARD_KEY] = (i, n)


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> Generator[None]:
    """Keep this shard's slice, after `-m`, `-k` and `--deselect` ran."""
    result = yield
    shard = config.stash.get(_SHARD_KEY, None)
    if shard is not None:
        i, n = shard
        kept = [item for k, item in enumerate(items) if k % n == i - 1]
        dropped = [item for k, item in enumerate(items) if k % n != i - 1]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
        items[:] = kept
    return result


_APIS_CLIENTS = (
    ("common.apis.client", "LiveApisClient"),
    ("data_mcp.upstream.client", "UpstreamClient"),
    ("presentation_mcp.assembler.client", "PlatformAssembler"),
    ("analysis_mcp.runner.derived", "RunnerClient"),
)


@pytest.fixture(autouse=True, scope="session")
def _replies_held_to_the_contract() -> Generator[None]:
    """A single member's environment lacks the other clients, so an absent package is left out."""
    clients = [
        getattr(import_module(module), name)
        for module, name in _APIS_CLIENTS
        if find_spec(module.partition(".")[0]) is not None
    ]
    with replies_held(*clients):
        yield


@pytest.fixture
def exported_spans() -> InMemorySpanExporter:
    _SPAN_EXPORTER.clear()
    return _SPAN_EXPORTER


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run every test from an empty directory, so the `.env` that `just env` writes can't leak in."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _reset_mcp_auth_gate() -> Any:
    """The bearer-token policy resolves once per process, so it must not leak into a later test."""
    yield
    mcp_auth.reset()


@pytest.fixture(autouse=True)
def _reset_row_budget() -> Any:
    """The row budget is one per process, so it and its open claims must not reach a later test."""
    yield
    set_row_budget(None)


@pytest.fixture(autouse=True)
def _reset_settings() -> Any:
    """The settings read are kept per process, so they must not reach a later test."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture(autouse=True)
def _reset_lifecycle() -> Any:
    """A lifespan leaves the process's one gate closed, and a later test may run none to open it."""
    yield
    LIFECYCLE.reset()


@pytest.fixture(autouse=True)
def _reset_record_lookup() -> Any:
    """The lookup client is one per process, and a lifespan's exit leaves it closed, so neither an
    open client nor the closed state may reach a later test.
    """
    yield
    if record_lookup_held():
        asyncio.run(reset_record_lookup())
