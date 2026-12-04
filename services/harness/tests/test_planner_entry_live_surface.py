"""The planner-entry live surface (`evals/planner_entry/live_surface.py`) refuses to
read anything but dev behind a local proxy, and stops a run once dev stopped
answering. No network."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from compiler.surface import ToolCallResult, ToolId
from data_mcp.get_data_digest import DEGRADED_FRAME_NOTE

EVAL_DIR = Path(__file__).resolve().parents[3] / "evals" / "planner_entry"


def _load(name: str) -> ModuleType:
    # Another test file may have loaded the module already; a second copy would hold
    # classes its own annotations do not name.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


_load("attribution")
live = _load("live_surface")


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("http://localhost:8083", True),
        ("http://127.0.0.1:8311/", True),
        ("https://dfo-dev-apis-zms5lj4zhq-nn.a.run.app", False),
        ("https://dfo-prod-apis.example.run.app", False),
    ],
)
def test_only_a_loopback_url_is_read(
    url: str, allowed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_APIS_URL", url)
    if allowed:
        assert live.apis_url() == url.rstrip("/")
    else:
        with pytest.raises(live.NotDevApisError):
            live.apis_url()


@pytest.mark.parametrize(
    ("host", "trusted", "refused"),
    [
        ("https://dfo-dev-apis-zms5lj4zhq-nn.a.run.app", False, False),
        ("https://dfo-prod-apis-abc-nn.a.run.app", True, True),
        (None, False, True),
        (None, True, False),
    ],
)
def test_the_listener_has_to_proxy_dev(
    host: str | None, trusted: bool, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "proxied_host", lambda port: host)
    if refused:
        with pytest.raises(live.NotDevApisError):
            live.check_dev_target("http://localhost:8083", trust_listener=trusted)
    else:
        live.check_dev_target("http://localhost:8083", trust_listener=trusted)


class _Tools:
    def __init__(self, watchdog: Any, *, fail_during: bool) -> None:
        self.watchdog = watchdog
        self.fail_during = fail_during
        self.calls = 0

    async def call_tool(self, **kwargs: Any) -> str:
        self.calls += 1
        if self.fail_during:
            self.watchdog.failure = "dev stopped answering"
        return "answer"


@pytest.mark.parametrize("fail_during", [False, True])
def test_a_call_after_dev_stopped_answering_raises(fail_during: bool) -> None:
    watchdog = live.ApisWatchdog("http://localhost:8083")
    tools = _Tools(watchdog, fail_during=fail_during)
    surface = live.LiveSurface(tools=tools, watchdog=watchdog)

    async def call() -> Any:
        return await surface.call_tool(tool=None, arguments={})

    if not fail_during:
        watchdog.failure = "dev stopped answering"
    with pytest.raises(live.DevApisUnavailableError):
        asyncio.run(call())
    # A call made after the failure was noticed never goes out.
    assert tools.calls == (1 if fail_during else 0)


@pytest.mark.parametrize(
    ("answers", "reads", "failure"),
    [
        # One slow answer is read again and the watch goes on.
        ([True, False, True, True], 4, None),
        # Every read of one check fails: dev is down and the watch stops.
        ([True, False, False, False], 4, "dev dfo-apis did not answer 4"),
    ],
    ids=["one-failed-read", "every-read-failed"],
)
def test_the_watchdog_stops_only_when_every_read_of_a_check_fails(
    monkeypatch: pytest.MonkeyPatch, answers: list[bool], reads: int, failure: str | None
) -> None:
    made: list[str] = []

    async def probe(url: str) -> None:
        made.append(url)
        if len(made) > len(answers):
            raise asyncio.CancelledError
        if not answers[len(made) - 1]:
            raise live.DevApisUnavailableError(f"dev dfo-apis did not answer {len(made)}")

    monkeypatch.setattr(live, "probe_apis", probe)

    async def watch() -> Any:
        watchdog = live.ApisWatchdog("http://localhost:8083", interval_s=0, read_again_s=0)
        watchdog.start()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(watchdog.wait(), timeout=5)
        return watchdog

    watchdog = asyncio.run(watch())
    assert (len(made) >= reads, watchdog.failure) == (True, failure)
    if failure is None:
        watchdog.raise_if_down()
    else:
        with pytest.raises(live.DevApisUnavailableError):
            watchdog.raise_if_down()


def test_a_dropped_session_leaves_the_stores_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each in-process server ends its lifespan, closing its stores, when its last
    session closes. `ParentSurface` opens no session of its own, so the surface keeps
    one session per server open for the whole block. Without them the stores a run reads its
    frames from would be rebuilt empty mid-run."""
    from common.materialisation import get_store as frame_store  # noqa: PLC0415
    from compiler.surface import ToolId  # noqa: PLC0415
    from data_mcp.definition_store.holder import get_store as definition_store  # noqa: PLC0415

    async def reachable(url: str, **_: Any) -> None:
        return None

    monkeypatch.setenv("DFO_APIS_URL", "http://localhost:8083")
    monkeypatch.setattr(live, "probe_apis", reachable)

    async def run() -> tuple[bool, bool]:
        async with live.open_live_surface(trust_listener=True, interval_s=3600) as surface:
            frames, definitions = frame_store(), definition_store()
            # Arguments the schema refuses: the call reaches the child and calls
            # nothing on dev.
            await surface.call_tool(
                tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={}
            )
            await surface.tools.aclose()
            await surface.list_tools()
            return frame_store() is frames, definition_store() is definitions

    assert asyncio.run(run()) == (True, True)


# Lists the live surface's tools, with dev's dfo-apis probe answering, and prints each
# as `[server, name]`.
_LIST_TOOLS = """
import asyncio, json
import live_surface as live

async def reachable(url, **_):
    return None

async def listed():
    async with live.open_live_surface(trust_listener=True, interval_s=3600) as surface:
        return [[tool.server, tool.name] for tool in await surface.list_tools()]

live.probe_apis = reachable
print(json.dumps(asyncio.run(listed())))
"""


def test_the_surface_lists_its_tools_without_the_presentation_url(tmp_path: Path) -> None:
    """The surface serves data-mcp and analysis-mcp alone, so a process without
    presentation-mcp's `PRESENTATION_PUBLIC_URL` lists the same tools as one with it.
    A fresh interpreter, since this one has long since read presentation-mcp's settings;
    it takes a few seconds of imports."""
    env = {key: value for key, value in os.environ.items() if key != "PRESENTATION_PUBLIC_URL"}
    env |= {"PYTHONPATH": str(EVAL_DIR), "DFO_APIS_URL": "http://localhost:8083"}
    done = subprocess.run(
        [sys.executable, "-c", _LIST_TOOLS],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    without = [tuple(tool) for tool in json.loads(done.stdout.splitlines()[-1])]

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DFO_APIS_URL", "http://localhost:8083")
        patch.setattr(live, "probe_apis", _reachable)
        listed = asyncio.run(_listed())

    assert {server for server, _ in without} == {"data-mcp", "analysis-mcp"}
    assert without == [(tool.server, tool.name) for tool in listed]


async def _reachable(url: str, **_: Any) -> None:
    return None


async def _listed() -> list[Any]:
    async with live.open_live_surface(trust_listener=True, interval_s=3600) as surface:
        return await surface.list_tools()


class _Surface:
    """A live surface whose `call_tool` answers `answer`, or raises it when it is an
    exception."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.misses: list[str] = []

    async def call_tool(self, *, tool: Any, arguments: Any, on_progress: Any = None) -> Any:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(
    ("answer", "faults"),
    [
        (ToolCallResult(is_error=False, text="ok"), []),
        (ToolCallResult(is_error=False, text=f"x {DEGRADED_FRAME_NOTE}"), ["degraded_fetch"]),
        (
            ToolCallResult(
                is_error=True,
                text="busy",
                structured_content={
                    "code": "upstream_timeout",
                    "message": "busy",
                    "retry_mode": "retry_after_delay",
                },
            ),
            ["transient_answer"],
        ),
        (
            ToolCallResult(
                is_error=True,
                text="broke",
                structured_content={
                    "code": "internal_error",
                    "message": "broke",
                    "retry_mode": "do_not_retry",
                },
            ),
            ["transient_answer"],
        ),
        (
            ToolCallResult(
                is_error=True,
                text="broke",
                structured_content={
                    "code": "internal",
                    "message": "broke",
                    "retry_mode": "correct_and_retry",
                },
            ),
            ["transient_answer"],
        ),
        (
            ToolCallResult(
                is_error=True,
                text="no",
                structured_content={
                    "code": "invalid_input",
                    "message": "no",
                    "retry_mode": "correct_and_retry",
                },
            ),
            [],
        ),
        (TimeoutError("no answer"), ["transport_failure"]),
        (RuntimeError("connection reset"), ["transport_failure"]),
    ],
    ids=[
        "clean",
        "degraded",
        "retry-after-delay",
        "harness-cause",
        "internal-code",
        "correct-and-retry",
        "timeout",
        "transport",
    ],
)
def test_the_fault_watch_keeps_what_dev_did_to_an_entrys_calls(
    answer: Any, faults: list[str]
) -> None:
    watch = live.FaultWatch(_Surface(answer))
    tool = ToolId(server="data-mcp", name="get_data")

    try:
        asyncio.run(watch.call_tool(tool=tool, arguments={}))
    except Exception:
        assert isinstance(answer, Exception)

    assert [fault["kind"] for fault in watch.faults] == faults


def test_a_dev_that_stopped_answering_is_not_a_fault_of_the_entry() -> None:
    watch = live.FaultWatch(_Surface(live.DevApisUnavailableError("down")))

    with pytest.raises(live.DevApisUnavailableError):
        asyncio.run(watch.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={}))

    assert watch.faults == []


def test_a_reader_of_dev_that_is_no_tool_call_is_watched_too() -> None:
    watch = live.FaultWatch(_Surface(ToolCallResult(is_error=False, text="ok")))

    async def read(texts: Any) -> Any:
        raise RuntimeError("scope read failed")

    with pytest.raises(RuntimeError):
        asyncio.run(watch.reader(read)(["Kenya"]))

    assert [fault["kind"] for fault in watch.faults] == ["transport_failure"]


@pytest.mark.parametrize("is_error", [False, True], ids=["registered", "refused"])
def test_the_fault_watch_keeps_the_definitions_a_stage_registered(is_error: bool) -> None:
    watch = live.FaultWatch(_Surface(ToolCallResult(is_error=is_error, text="x")))
    arguments = {"spec_id": "spec_" + "0" * 32, "identity": {"a": 1}}

    asyncio.run(
        watch.call_tool(
            tool=ToolId(server="data-mcp", name="resolve_definition"), arguments=arguments
        )
    )
    asyncio.run(watch.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={}))

    assert watch.definitions == ([] if is_error else [arguments])
