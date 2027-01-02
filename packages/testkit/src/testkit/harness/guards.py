"""The autouse fixtures every suite that drives the harness runs under.

Each conftest that drives the harness (`services/harness/tests`, `evals/tests`,
`packages/testkit/tests/harness`) binds them with
`from testkit.harness.guards import *`, so `__all__` is the one list of them.
pytest keys a fixture, its override and its autouse order on its name, so the
names stay as written.

They run every test with the studio shared secret unset, and reset
`common.service.auth`'s process-wide bearer-token policy after every test.
Every test runs with `STUDIO_HISTORY=digest` unless it sets the variable
itself, so the recorded request fixtures, whose conversations would otherwise
take an arm from a hash of their ids under the code default `split`, pin the
digest opening.
Every test runs with a blank `STUDIO_TITLE_MODEL` unless it sets the variable
itself, so no app a test builds as the server does calls a model for a title.
A developer who has set `STUDIO_API_TOKEN` in the shell would otherwise have
every test request's bearer token refused. A blank value is the setting unset.
No `.env` file reaches `Settings`, since the root conftest's `_isolate_dotenv`
chdirs every test into an empty `tmp_path`.

`_reset_mcp_auth_gate` overrides the workspace-root conftest's fixture of the
same name, which makes the same `common.service.auth` reset.

`runner` answers every call the analysis verbs make to dfo-apis' analysis
runner, and every read of a frame it stored, from the replies recorded in
`services/harness/tests/fixtures/runner_replies.json`, through analysis-mcp's
own replay (`services/analysis-mcp/tests/support/runner_replay.py`, which says
how to record more).

`_admitted_release` holds `chart_limits.RELEASE` as the release
presentation-mcp admitted, so every chart decision reads its limits;
`chart_limits.admit` holds another table for one test.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import common.service.logging as common_logging
import pytest
from _pytest.logging import LogCaptureHandler
from analysis_mcp.runner.derived import runner_holder
from common.materialisation.stores.holder import set_store as set_frame_store
from common.service import auth as mcp_auth
from common.service.caller import set_supplied_caller, set_supplied_end_caller, set_supplied_turn
from common.service.settings import reset_settings
from data_mcp.definitions.holder import set_store as set_definition_store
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

_REPO = Path(__file__).resolve().parents[5]
_RUNNER_REPLIES = _REPO / "services" / "harness" / "tests" / "fixtures" / "runner_replies.json"


def _load_runner_replay() -> ModuleType:
    """analysis-mcp's `runner_replay`, loaded from its file: that suite's tests are
    no package another suite imports from."""
    path = _REPO / "services" / "analysis-mcp" / "tests" / "support" / "runner_replay.py"
    spec = importlib.util.spec_from_file_location("harness_tests_runner_replay", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_runner_replay = _load_runner_replay()


@pytest.fixture(autouse=True)
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The analysis runner the verbs call and the derived frames the harness reads,
    answering from the replies recorded for this suite, so no test reaches a
    network."""
    yield _runner_replay.replayed_runner(monkeypatch, replies_path=_RUNNER_REPLIES)
    runner_holder.set(None)


# An address nothing listens on, which every dfo-apis origin a test does not set reads.
# A developer's local dfo-apis proxy listens on the settings' default, `localhost:8083`.
_UNREACHABLE_APIS = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def _no_dfo_apis(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every dfo-apis origin a test does not set at `_UNREACHABLE_APIS`, so a
    test reaches no dfo-apis on any machine. Every settings object reads
    `DFO_APIS_URL`, and each service caches its own in a `SettingsAccessor`, so every
    accessor is emptied before the test and after it, and the next read sees the
    origin the test runs under. A test that needs a platform patches
    `presentation_mcp.assembler.client.PlatformAssembler` or sets the origin itself."""
    monkeypatch.setenv("DFO_APIS_URL", _UNREACHABLE_APIS)
    reset_settings()
    yield
    reset_settings()


@pytest.fixture(autouse=True)
def _admitted_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold `chart_limits.RELEASE` as the release presentation-mcp admitted, so
    `harness.cards.charts.limits.limits()` reads its table in a test that runs
    no presentation-mcp lifespan. A lifespan a test runs replaces it while it
    runs; the hold is undone after every test."""
    admit(monkeypatch, LIMITS)


@pytest.fixture(autouse=True)
def _no_shared_secret_from_the_developer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test with `STUDIO_API_TOKEN` unset."""
    monkeypatch.setenv("STUDIO_API_TOKEN", "")


@pytest.fixture(autouse=True)
def _digest_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test on the `digest` history arm unless it sets
    `STUDIO_HISTORY` itself (`harness.settings.HistorySettings`)."""
    monkeypatch.setenv("STUDIO_HISTORY", "digest")
    monkeypatch.delenv("STUDIO_HISTORY_FULL_SHARE", raising=False)


@pytest.fixture(autouse=True)
def _no_session_titles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test with no title model unless it sets `STUDIO_TITLE_MODEL`
    itself (`harness.settings.Settings.studio_title_model`)."""
    monkeypatch.setenv("STUDIO_TITLE_MODEL", "")


@pytest.fixture(autouse=True)
def _no_graph_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve no entity name through the graph unless a test says how.

    The translator resolves names that match no label in process
    (`harness.pipeline.translation.discovery.definitions.resolve_entity_refs`), which would
    otherwise reach
    whatever upstream the process holds. A test that wants outcomes patches
    `data_mcp.upstream.resolution.resolve_entities` itself.
    """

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
    """Name no entity through the graph unless a test says how.

    A run asks the graph for the names of the entities of its short series
    that the approved source labels none for
    (`harness.pipeline.execution.statistics.default_label_refs`),
    and dfo-apis for the labels a calculation's rows give its codes (`read_row_labels`),
    which would otherwise reach whatever upstream the process holds. A test that wants
    names patches either in `harness.pipeline.execution.statistics` itself.
    """

    async def describe_nothing(dcids: Sequence[str]) -> dict[str, Any]:
        del dcids
        return {}

    async def label_nothing(*_: Any, **__: Any) -> dict[tuple[str, str], str]:
        return {}

    monkeypatch.setattr("harness.pipeline.execution.statistics.describe_nodes", describe_nothing)
    monkeypatch.setattr("harness.pipeline.execution.statistics.read_row_labels", label_nothing)


@pytest.fixture(autouse=True)
def _no_graph_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no node through the graph unless a test says how.

    The translator climbs a breakdown's named codes up their hierarchy through
    the node door in process
    (`harness.pipeline.translation.discovery.definitions.fetch_code_paths`), which
    would otherwise reach whatever upstream the process holds. Every dcid reads
    as not held; a test that wants nodes passes `describe_nodes` or patches
    `data_mcp.upstream.nodes.describe_nodes` itself.
    """

    async def hold_nothing(dcids: Sequence[str]) -> dict[str, node_lookup.NodeOutcome]:
        return {dcid: NotHeldEntry(ref=dcid, status="not_held") for dcid in dcids}

    monkeypatch.setattr(node_lookup, "describe_nodes", hold_nothing)


@pytest.fixture(autouse=True)
def _reset_mcp_auth_gate() -> Any:
    """Give every test a known starting state for `common.service.auth`'s policy.

    `common.service.auth` resolves its bearer-token policy once per process, first
    caller wins, and this suite (like every workspace member's) can run in
    the same process as every other test file. A test that resolves it
    (directly, or by building any FastMCP app that calls `apply_gate`) must
    not leave that resolution for a later test to see.
    """
    yield
    mcp_auth.reset()


@pytest.fixture(autouse=True)
def _reset_lazy_holders() -> Iterator[None]:
    """Leave the process holders a test reaches outside a server lifespan empty.

    Harness code run with no lifespan makes each holder build its lazy default
    and keep it: the frame store (the Studio app's chart and card reads,
    `frame_rows`), data-mcp's definition store (search and discovery tools) and
    data-mcp's upstream client. A later test would read that leftover. For the
    frame store it does even under a lifespan: analysis-mcp's installs its own
    store only when none is set, so a fixture handing that lifespan a store
    (`_build_store`) would be ignored. The values are dropped unclosed: each was
    built on the test's own event loop, closed by the time this teardown runs,
    and the in-memory stores hold nothing to close.
    """
    yield
    set_frame_store(None)
    set_definition_store(None)
    set_upstream_client(None)


# The loggers `common.service.logging.configure_logging` sets besides the root.
_CONFIGURED_LOGGERS = (*common_logging.UVICORN_LOGGERS, "opentelemetry.context")


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """Undo `configure_logging` after a test that runs it, as `create_app` and its
    lifespan do. It sets the root logger to INFO, replaces the root handlers with
    a stream handler, and marks the process configured, so every later test on
    the worker would capture other modules' INFO records in `caplog` and print
    them to stderr. The root level and handlers, the loggers it touches, and its
    configured flag go back to what they were before the test. Handlers pytest's
    logging plugin adds for the teardown phase stay: the plugin removes them."""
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
    """Leave no owed work of a cut segment held after a test
    (`harness.turn.loop.pending_owed_work`). Each test runs on a loop of its
    own, so a task one test left behind could never finish under the next,
    and the shutdown wait (`harness.studio.stream.stream.LiveOwners.wait`) would
    see it. A test run that never imported the loop has none."""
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
    """Every test starts with `MODEL_NAME` and `PLANNER_MODEL_NAME` set to the
    code defaults, so a shell that sets either cannot change the model a test
    that pins none gets. The root conftest's `_isolate_dotenv` chdirs every test
    into an empty `tmp_path`, so no `.env` file reaches `Settings`.
    Autouse fixtures run before the others, so `helium_studio` and a test's
    own `setenv` still win.
    """
    monkeypatch.setenv("MODEL_NAME", Settings.model_fields["model_name"].default)
    monkeypatch.setenv(
        "PLANNER_MODEL_NAME", AgentSettings.model_fields["planner_model_name"].default
    )


@pytest.fixture(autouse=True)
def _reset_conversation_identity() -> Any:
    """Leave no conversation, turn, or supplied caller, end caller or turn set after a
    test.

    A test function that is not a coroutine runs in the session's own context,
    so a `current_conversation_id.set(...)` it makes would name that
    conversation on every MCP call of the tests after it.
    """
    yield
    current_conversation_id.set(NO_CONVERSATION)
    current_conversation_key.set(None)
    current_turn_id.set(None)
    current_history.set(None)
    set_supplied_caller(None)
    set_supplied_end_caller(None)
    set_supplied_turn(None)
