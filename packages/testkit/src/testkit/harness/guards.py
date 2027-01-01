"""The autouse fixtures every suite that drives the harness runs under.

Each conftest binds them with `from testkit.harness.guards import *`, so `__all__` is the one list
of them. pytest keys a fixture, its override and its autouse order on its name, so the names stay as
written. `_reset_mcp_auth_gate` overrides the workspace-root conftest's fixture of the same name.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import common.service.logging as common_logging
import pytest
from _pytest.logging import LogCaptureHandler
from analysis_mcp.runner.derived import runner_holder
from common.materialisation.stores.holder import set_store as set_frame_store
from common.service import auth as mcp_auth
from common.service.caller import set_supplied_caller, set_supplied_end_caller, set_supplied_turn
from common.service.settings import reset_settings
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.graph_wire import NotHeldEntry
from data_mcp.upstream.holder import set_client as set_upstream_client
from harness.agents.models.settings import AgentSettings
from harness.pipeline.surface.context import (
    NO_CONVERSATION,
    current_conversation_id,
    current_conversation_key,
    current_history,
    current_turn_id,
)
from harness.settings import Settings

from testkit.harness.analysis_reads import hold_no_dataset
from testkit.harness.chart_limits import LIMITS, admit

__all__ = [
    "_admitted_release",
    "_default_model_settings",
    "_digest_history",
    "_no_dfo_apis",
    "_no_graph_names",
    "_no_graph_nodes",
    "_no_graph_resolve",
    "_no_owed_work_left",
    "_no_session_titles",
    "_no_shared_secret_from_the_developer_env",
    "_reset_conversation_identity",
    "_reset_lazy_holders",
    "_reset_mcp_auth_gate",
    "_restore_logging",
    "runner",
]


@pytest.fixture(autouse=True)
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    hold_no_dataset(monkeypatch)
    yield
    runner_holder.set(None)


# An address nothing listens on. A developer's local dfo-apis proxy listens on the settings'
# default, `localhost:8083`.
_UNREACHABLE_APIS = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def _no_dfo_apis(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every dfo-apis origin a test does not set at `_UNREACHABLE_APIS`. Each service caches
    its settings in a `SettingsAccessor`, so every accessor is emptied before and after the test.
    """
    monkeypatch.setenv("DFO_APIS_URL", _UNREACHABLE_APIS)
    reset_settings()
    yield
    reset_settings()


@pytest.fixture(autouse=True)
def _admitted_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set `chart_limits.RELEASE` as the admitted release, for a test that runs no presentation-mcp
    lifespan. A lifespan a test runs replaces it.
    """
    admit(monkeypatch, LIMITS)


@pytest.fixture(autouse=True)
def _no_shared_secret_from_the_developer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's `STUDIO_API_TOKEN` would have every test request's bearer token refused."""
    monkeypatch.setenv("STUDIO_API_TOKEN", "")


@pytest.fixture(autouse=True)
def _digest_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """The code default `split` picks an arm from a hash of the conversation id, and the recorded
    request fixtures pin the `digest` opening.
    """
    monkeypatch.setenv("STUDIO_HISTORY", "digest")
    monkeypatch.delenv("STUDIO_HISTORY_FULL_SHARE", raising=False)


@pytest.fixture(autouse=True)
def _no_session_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this, an app a test builds as the server does would call a model for a title."""
    monkeypatch.setenv("STUDIO_TITLE_MODEL", "")


@pytest.fixture(autouse=True)
def _no_graph_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that wants outcomes patches `data_mcp.upstream.resolution.resolve_entities`."""

    async def resolve_nothing(
        scope: Mapping[str, Sequence[str]],
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
        return {
            role: {name: resolution.NotFound(near_matches=[]) for name in names}
            for role, names in scope.items()
        }

    monkeypatch.setattr(resolution, "resolve_entities", resolve_nothing)


@pytest.fixture(autouse=True)
def _no_graph_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that wants names patches either function in `harness.pipeline.execution.statistics`."""

    async def describe_nothing(dcids: Sequence[str]) -> dict[str, Any]:
        del dcids
        return {}

    async def label_nothing(*_: Any, **__: Any) -> dict[tuple[str, str], str]:
        return {}

    monkeypatch.setattr("harness.pipeline.execution.statistics.describe_nodes", describe_nothing)
    monkeypatch.setattr("harness.pipeline.execution.statistics.read_row_labels", label_nothing)


@pytest.fixture(autouse=True)
def _no_graph_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every dcid reads as unknown. A test that wants nodes passes or patches `describe_nodes`."""

    async def hold_nothing(dcids: Sequence[str]) -> dict[str, node_lookup.NodeOutcome]:
        return {dcid: NotHeldEntry(ref=dcid, status="not_held") for dcid in dcids}

    monkeypatch.setattr(node_lookup, "describe_nodes", hold_nothing)


@pytest.fixture(autouse=True)
def _reset_mcp_auth_gate() -> Any:
    """`common.service.auth` resolves its bearer-token policy once per process, first caller wins,
    so a test that resolves it must not leave that for a later test.
    """
    yield
    mcp_auth.reset()


@pytest.fixture(autouse=True)
def _reset_lazy_holders() -> Iterator[None]:
    """Empty the process holders a test fills outside a server lifespan, which a later test would
    read. analysis-mcp's lifespan installs its frame store only when none is set, so a leftover
    would make it ignore a store a fixture hands it.

    The values are dropped unclosed: each was built on the test's event loop, closed by the time
    this runs, and the in-memory stores have nothing to close.
    """
    yield
    set_frame_store(None)
    set_upstream_client(None)


_CONFIGURED_LOGGERS = (*common_logging.UVICORN_LOGGERS, "opentelemetry.context")


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """Undo `configure_logging` after a test that runs it, or every later test on the worker would
    capture other modules' INFO records in `caplog`. Handlers pytest's logging plugin adds for
    the teardown phase stay: the plugin removes them.
    """
    root = logging.getLogger()
    configured = common_logging.configured
    level = root.level
    handlers = list(root.handlers)
    loggers = [logging.getLogger(name) for name in _CONFIGURED_LOGGERS]
    states = [(logger.level, list(logger.handlers), logger.propagate) for logger in loggers]
    yield
    common_logging.configured = configured
    root.setLevel(level)
    root.handlers = [
        handler
        for handler in root.handlers
        if handler in handlers or isinstance(handler, LogCaptureHandler)
    ]
    for logger, (logger_level, logger_handlers, propagate) in zip(loggers, states, strict=True):
        logger.setLevel(logger_level)
        logger.handlers = logger_handlers
        logger.propagate = propagate


@pytest.fixture(autouse=True)
def _no_owed_work_left() -> Iterator[None]:
    """Each test runs on its own event loop, so owed work one test left behind could never finish,
    and a later shutdown wait would see it.
    """
    yield
    turn_loop = sys.modules.get("harness.turn.loop")
    if turn_loop is None:
        return
    for task in turn_loop.pending_owed_work():
        # The test's loop may be closed by now; the task then never runs on.
        with contextlib.suppress(RuntimeError):
            task.cancel()
    turn_loop.OWED_WORK.clear()


@pytest.fixture(autouse=True)
def _default_model_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell that sets either model setting must not change a test's model. Autouse fixtures run
    before the others, so `helium_studio` and a test's `setenv` still win.
    """
    monkeypatch.setenv("MODEL_NAME", Settings.model_fields["model_name"].default)
    monkeypatch.setenv(
        "PLANNER_MODEL_NAME", AgentSettings.model_fields["planner_model_name"].default
    )


@pytest.fixture(autouse=True)
def _reset_conversation_identity() -> Any:
    """A test that is not a coroutine runs in the session's context, so a
    `current_conversation_id.set(...)` it makes would name that conversation on every MCP call of
    the tests after it.
    """
    yield
    current_conversation_id.set(NO_CONVERSATION)
    current_conversation_key.set(None)
    current_turn_id.set(None)
    current_history.set(None)
    set_supplied_caller(None)
    set_supplied_end_caller(None)
    set_supplied_turn(None)
