"""Workspace-wide pytest configuration.

Lives at the workspace root so it applies to every member's suite, whether
run together (`just test`) or one at a time (`just test-harness`).

`PYTEST_SHARD=i/n` (1 <= i <= n) runs one slice of the collected tests.
The item at 0-based position k in collection order stays when `k % n == i - 1`.
The slice is taken after `-m`, `-k` and `--deselect`, so the n shards of one
selection are disjoint and together cover it. CI sets it on the pytest matrix
jobs. Unset, it changes nothing. Any other value is a usage error.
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

# `pg_empty_engine`, which the harness suite and the evals build on, and the failure of a test
# whose reply dfo-apis' contract refuses, though the code under test caught the refusal, and
# `native_readers`, which sets what the /v2 readers need.
pytest_plugins = ["testkit.native", "testkit.postgres", "testkit.refusals_plugin"]

# presentation-mcp's `Settings` has no default for `PRESENTATION_PUBLIC_URL`, and
# any suite that starts presentation-mcp (the harness runs it in process) or calls its
# tools reads them (`presentation_mcp.settings.settings`). Set at import time, before
# any test reads them.
os.environ.setdefault("LIVE_REFRESH_PRINCIPAL", "deletion-check-refresh")
# A developer's own service account would have the suites ask Google for tokens.
os.environ.pop("APIS_SERVICE_ACCOUNT", None)
os.environ.setdefault("PRESENTATION_PUBLIC_URL", "http://localhost:8080/mcp/presentation")

# presentation-mcp's `PRESENTATION_RELEASE_REQUIRED` defaults to true, which
# retries an unreachable platform for 90 s and then fails startup. No suite
# runs a real platform, so a server started without a stub comes up tool-less
# at once instead. A test that wants the deployed behaviour passes
# `presentation_release_required=True` to `Settings`.
os.environ.setdefault("PRESENTATION_RELEASE_REQUIRED", "false")

# presentation-mcp's lifespan starts a chart worker process and, with
# `CHART_WORKER_WARM` on, has it import the renderer at once, about 0.3 s of
# CPU per server start. Most servers the suites start never draw a chart, so
# the worker starts on its first render instead.
os.environ.setdefault("CHART_WORKER_WARM", "false")

# OpenTelemetry permits exactly one global TracerProvider per process and logs
# a warning while ignoring any later one. `testpaths` collects every member's
# suite into this one process, so the provider is installed once, here, and
# every span test across every package shares it and the `exported_spans`
# fixture, which empties the exporter between them.
_SPAN_EXPORTER = InMemorySpanExporter()
_SPAN_PROVIDER = TracerProvider()
_SPAN_PROVIDER.add_span_processor(SimpleSpanProcessor(_SPAN_EXPORTER))
trace.set_tracer_provider(_SPAN_PROVIDER)


_SHARD_KEY: pytest.StashKey[tuple[int, int]] = pytest.StashKey()


def pytest_configure(config: pytest.Config) -> None:
    """Parse `PYTEST_SHARD` on the xdist controller and on every worker."""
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
    """Keep this shard's round-robin slice, after `-m`, `-k` and `--deselect` ran."""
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


# Each class that sends dfo-ai's requests to dfo-apis, by its module.
_APIS_CLIENTS = (
    ("common.apis.client", "LiveApisClient"),
    ("data_mcp.upstream.client", "UpstreamClient"),
    ("presentation_mcp.assembler.client", "PlatformAssembler"),
    ("analysis_mcp.runner.derived", "RunnerClient"),
)


@pytest.fixture(autouse=True, scope="session")
def _replies_held_to_the_contract() -> Generator[None]:
    """Every reply a dfo-apis client receives, in any member's suite, is held to the pinned
    contract (`testkit.apis_clients`). `uv run --package <member>` installs that member and
    its dependencies alone, so a client whose package is absent is left out."""
    clients = [
        getattr(import_module(module), name)
        for module, name in _APIS_CLIENTS
        if find_spec(module.partition(".")[0]) is not None
    ]
    with replies_held(*clients):
        yield


@pytest.fixture
def exported_spans() -> InMemorySpanExporter:
    """The shared in-memory exporter, emptied so a test sees only its own spans."""
    _SPAN_EXPORTER.clear()
    return _SPAN_EXPORTER


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run every test from an empty directory so a real `.env` can't leak in.

    `BaseServiceSettings` sets `env_file=".env"`, a relative path that
    pydantic-settings resolves against the working directory. `just env` writes
    exactly such a file at the workspace root, so without this fixture that
    file becomes an input to the suite, and assertions about default values
    pass or fail depending on what it happens to contain.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _reset_mcp_auth_gate() -> Any:
    """`common.service.auth` resolves its bearer-token policy once per process
    (first caller wins), and every member's suite runs in this one process,
    so a test that resolves it (directly, or by building any FastMCP app
    that calls `apply_gate`) must not leak into a later, unrelated test.
    """
    yield
    mcp_auth.reset()


@pytest.fixture(autouse=True)
def _reset_row_budget() -> Any:
    """`common.service.row_budget` holds one budget per process, and every member's
    suite runs in this one process, so a budget a test installs, and any
    claim it leaves open, must not reach a later test. The next
    `row_budget()` builds a fresh one from settings.
    """
    yield
    set_row_budget(None)


@pytest.fixture(autouse=True)
def _reset_settings() -> Any:
    """Every member's suite runs in this one process, so the settings a
    `common.service.settings.SettingsAccessor` holds, read from one test's
    environment or set by it, must not reach a later test. The reset reads nothing,
    so the next read sees the environment the test runs under."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture(autouse=True)
def _reset_lifecycle() -> Any:
    """`common.service.lifecycle.LIFECYCLE` is one per process, and a test that runs a
    service lifespan leaves its gate closed as the lifespan ends. Every member's suite
    runs in this one process, so the next test, which may run no lifespan, gets the gate
    open again with no kept task of an earlier test."""
    yield
    LIFECYCLE.reset()


@pytest.fixture(autouse=True)
def _reset_record_lookup() -> Any:
    """`common.materialisation.records.record_lookup` holds one dfo-apis client per process,
    which a service lifespan with a frame store bucket installs and, on exit, closes,
    after which a lookup answers `NameUnread`. Every member's suite runs in this one
    process, so neither the client, left open, nor the closed state may reach a later
    test. A test that installed none costs nothing; one that did has its client closed
    on a short-lived event loop.
    """
    yield
    if record_lookup_held():
        asyncio.run(reset_record_lookup())
