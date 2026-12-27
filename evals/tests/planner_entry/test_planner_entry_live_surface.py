"""The planner-entry live surface (`evals/src/evals/planner_entry/live_surface.py`) refuses to
read anything but dev behind a local proxy, and stops a run once dev stopped
answering. No network."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner.derived import DerivedUnread
from common.apis.errors import LiveApisError
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline
from common.service.settings import Readers, readers
from data_mcp.get_data.digest import DEGRADED_FRAME_NOTE
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from dfo_frame_grammar import Frame
from evals.planner_entry import live_surface as live
from evals.planner_entry import record
from fastmcp.tools import ToolResult
from harness.pipeline.surface.tool_surface import ToolCallResult
from pydantic import SecretStr
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response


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


@pytest.mark.parametrize("case", ["ready", "wrong-node", "docs", "redirect", "down"])
async def test_probe_requires_the_native_graph_control(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = "http://localhost:8083"
    sent: list[httpx2.Request] = []
    node = {"id": "country/KEN", "kind": "place", "label": "Kenya", "origin": "base"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        assert request.method == "GET"
        assert request.url.path == "/v2/graph/node/detail"
        assert dict(request.url.params) == {"id": "country/KEN"}
        match case:
            case "ready":
                return httpx2.Response(200, json=node)
            case "wrong-node":
                return httpx2.Response(200, json={**node, "id": "country/GHA"})
            case "docs":
                return off_contract(
                    httpx2.Response(200, text="<html>Documentation</html>"),
                    reason="a proxy answered the API operation with an HTML page",
                )
            case "redirect":
                return off_contract(
                    httpx2.Response(308, headers={"Location": "/docs"}),
                    reason="the native probe must reject a redirect to documentation",
                )
            case _:
                return problem_response("service_unavailable")

    async_client = httpx2.AsyncClient
    monkeypatch.setattr(
        live.httpx2,
        "AsyncClient",
        lambda **kwargs: async_client(transport=StubTransport(reply, apis=base), **kwargs),
    )

    if case == "ready":
        await live.probe_apis(base)
    else:
        with pytest.raises(live.DevApisUnavailableError, match="/v2/graph/node/detail"):
            await live.probe_apis(base)
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("case", "code", "retryable"),
    [
        ("canonical", None, False),
        ("withdrawn", "version_withdrawn", False),
        ("redirect", "response_invalid", False),
        ("rows-refused", "deadline_exceeded", True),
        ("wrong-version", "response_invalid", False),
        ("missing-canonical", "upstream_error", True),
    ],
)
async def test_archived_derived_rows_use_only_the_certified_version(
    case: str, code: str | None, retryable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    archived = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
    canonical = FrameRef(spec_id="spec_" + "3" * 32, content_version="cv_" + "4" * 32)
    other = FrameRef(spec_id=canonical.spec_id, content_version="cv_" + "5" * 32)
    path = (
        f"/internal/presentation/datasets/{archived.spec_id}/versions/"
        f"{archived.content_version}/reference"
    )
    requested: list[str] = []
    fetched: list[FrameRef] = []
    opened: list[FrameRef] = []
    frame = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:Test",
                "recipient": "country/KEN",
                "time_period": "2020",
                "unit": "Percent",
                "value": 27.0,
            }
        ],
    )

    def reference(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        assert request.method == "GET"
        assert request.url.path == path
        assert request.headers["x-dfo-principal"] == "refresh-grant"
        if case == "withdrawn":
            return problem_response("version_withdrawn")
        if case == "redirect":
            return off_contract(
                httpx2.Response(308, headers={"Location": f"/v2/datasets/{canonical.spec_id}"}),
                reason="the exact saved reference must refuse a link to a dataset head",
            )
        return httpx2.Response(
            200, json={"dataset": canonical.spec_id, "version": canonical.content_version}
        )

    async def read_rows(ref: FrameRef, *, deadline: CallDeadline, place_types: bool) -> ToolResult:
        fetched.append(ref)
        assert deadline.remaining() > 0
        assert place_types is False
        if case == "rows-refused":
            return ToolResult(
                content=[],
                is_error=True,
                structured_content={"code": "upstream_error", "message": "Read timed out"},
                meta={
                    "org.one.dfo/refusal": {
                        "upstream_code": "deadline_exceeded",
                        "retry_mode": "retry_after_delay",
                    }
                },
            )
        served = other if case == "wrong-version" else canonical
        return ToolResult(content=[], structured_content={"frame_ref": served.model_dump()})

    class Store:
        async def get(self, ref: FrameRef) -> tuple[Frame, None] | None:
            opened.append(ref)
            key = other if case == "missing-canonical" else canonical
            return (frame, None) if ref == key else None

    def legacy(*args: object) -> None:
        pytest.fail("the archived frame used the legacy derived reader")

    base = "https://apis.test"
    monkeypatch.setattr(live, "derived_file", legacy, raising=False)
    monkeypatch.setattr(live, "read_saved_rows", read_rows, raising=False)
    monkeypatch.setattr(live, "get_frame_store", Store)
    surface = live.LiveSurface(
        tools=live.ParentSurface(servers=(), executor=live.child_executor),
        watchdog=live.ApisWatchdog(base),
    )
    async with UpstreamClient(
        settings=DataSettings(dfo_apis_url=base, live_refresh_principal=SecretStr("refresh-grant")),
        transport=StubTransport(reference, apis=base),
    ) as client:
        monkeypatch.setattr(live, "data_upstream_client", lambda: client, raising=False)
        if code is None:
            assert await surface.read_frame(archived) is frame
        else:
            with pytest.raises(DerivedUnread) as refused:
                await surface.read_frame(archived)
            assert (refused.value.code, refused.value.retryable) == (code, retryable)

    assert requested == [path]
    assert fetched == ([] if case in {"withdrawn", "redirect"} else [canonical])
    assert opened == ([canonical] if case in {"canonical", "missing-canonical"} else [])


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
        return await surface.call_tool(op=None, arguments={})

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


@pytest.mark.parametrize("recording", [False, True])
async def test_live_planner_refuses_rollback_before_opening_a_session(
    monkeypatch: pytest.MonkeyPatch, recording: bool
) -> None:
    readers.set(Readers(native=False))
    monkeypatch.setenv("DFO_APIS_URL", "http://localhost:8083")

    async def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A rollback process must not probe the API")

    monkeypatch.setattr(live, "probe_apis", unexpected)
    with pytest.raises(RuntimeError, match="native"):
        if recording:
            async with record.at_apis(1):
                pytest.fail("The recorder accepted rollback readers")
        else:
            await _listed()


async def test_the_recording_transport_refuses_legacy_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readers.set(Readers(native=True))
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture")

    async def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A v1 request reached the transport")

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", unexpected)
    async with record.at_apis(1, base_url="http://localhost:8083") as exchange:
        with pytest.raises(LiveApisError) as caught:
            await exchange("GET", "/api/graph/nodes", None)
        assert caught.value.code == "legacy_route_disabled"


def test_a_dropped_session_leaves_the_stores_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each in-process server ends its lifespan, closing its stores, when its last
    session closes. `ParentSurface` opens no session of its own, so the surface keeps
    one session per server open for the whole block. Without them the stores a run reads its
    frames from would be rebuilt empty mid-run."""
    from common.materialisation.stores.holder import get_store as frame_store  # noqa: PLC0415
    from data_mcp.definitions.holder import get_store as definition_store  # noqa: PLC0415

    async def reachable(url: str, **_: Any) -> None:
        return None

    monkeypatch.setenv("DFO_APIS_URL", "http://localhost:8083")
    readers.set(Readers(native=True))
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture")
    monkeypatch.setattr(live, "probe_apis", reachable)

    async def run() -> tuple[bool, bool]:
        async with live.open_live_surface(trust_listener=True, interval_s=3600) as surface:
            frames, definitions = frame_store(), definition_store()
            # Arguments the schema refuses: the call reaches the child and calls
            # nothing on dev.
            await surface.call_tool(op="aggregate", arguments={})
            await surface.tools.aclose()
            await surface.list_tools()
            return frame_store() is frames, definition_store() is definitions

    assert asyncio.run(run()) == (True, True)


# Lists the live surface's tools, with dev's dfo-apis probe answering, and prints each
# as `[server, name]`.
_LIST_TOOLS = """
import asyncio, json
from evals.planner_entry import live_surface as live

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
    env |= {
        "DFO_APIS_URL": "http://localhost:8083",
        "LIVE_REFRESH_PRINCIPAL": "fixture",
        "V2_GRAPH_ENABLED": "true",
        "V2_COMPONENTS_ENABLED": "true",
        "V2_PRESENTATION_ENABLED": "true",
    }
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
        readers.set(Readers(native=True))
        patch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture")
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

    async def call_tool(self, *, op: Any, arguments: Any, on_progress: Any = None) -> Any:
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
    try:
        asyncio.run(watch.call_tool(op="get_data", arguments={}))
    except Exception:
        assert isinstance(answer, Exception)

    assert [fault["kind"] for fault in watch.faults] == faults


def test_a_dev_that_stopped_answering_is_not_a_fault_of_the_entry() -> None:
    watch = live.FaultWatch(_Surface(live.DevApisUnavailableError("down")))

    with pytest.raises(live.DevApisUnavailableError):
        asyncio.run(watch.call_tool(op="get_data", arguments={}))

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

    asyncio.run(watch.call_tool(op="resolve_definition", arguments=arguments))
    asyncio.run(watch.call_tool(op="get_data", arguments={}))

    assert watch.definitions == ([] if is_error else [arguments])
