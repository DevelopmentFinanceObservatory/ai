"""A read-only surface over deployed dev, for translating and running a plan live.

The process listening at `DFO_APIS_URL` has to be a `cloud-run-proxy` to a `dfo-dev-` host, so a run
never reads prod. `trust_listener=True` lets a local dfo-apis through, whose upstreams this module
cannot see.

The proxy can stop forwarding mid-run with no error, after which every call answers a polite refusal
and a scored run looks like a planner fault. `ApisWatchdog` stops the run instead. It reads again
before it gives up, so one slow Graph read under load leaves the run going.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import subprocess
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from typing import Any
from urllib.parse import urlsplit

import httpx2
from analysis_mcp.opspec.identity import OP_SPEC_HASH_PREFIX
from analysis_mcp.runner.derived import DerivedUnread
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.errors import RESPONSE_INVALID, ApisCallError
from common.apis.frame_reference import read_saved_frame
from common.apis.parsers import text
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, current_call_deadline
from data_mcp.get_data.digest import DEGRADED_FRAME_NOTE
from data_mcp.get_data.saved_rows import read_saved_rows
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import settings as data_settings
from data_mcp.upstream import resolution
from data_mcp.upstream.holder import get_client as data_upstream_client
from data_mcp.upstream.nodes import NodeOutcome
from dfo_frame_grammar import Frame
from fastmcp import Client
from harness.agents.host.surface import child_executor, studio_deadlines
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.definitions import graph_describe, graph_resolve
from harness.settings import Settings

from evals.planner_entry.attribution import (
    DEGRADED_FETCH,
    TRANSIENT_ANSWER,
    TRANSPORT_FAILURE,
    tool_refusal_is_dev_fault,
)

RESOLVE_DEFINITION = "resolve_definition"
DEFAULT_APIS_URL = "http://localhost:8083"
WATCH_INTERVAL_S = 30.0
PROBE_TIMEOUT_S = 10.0
_PROBE_PATH = "/v2/graph/node/detail"
_PROBE_NODE = "country/KEN"
READS_BEFORE_DOWN = 3
READ_AGAIN_S = 5.0
DEV_HOST_MARK = "dfo-dev-"

_PROXY_HOST = re.compile(r"-host\s+(\S+)")


class DevApisUnavailableError(RuntimeError):
    """Dev's dfo-apis does not answer at the URL the surface reads, or stopped during the run."""


class NotDevApisError(RuntimeError):
    """The URL the surface would read is not dev's dfo-apis behind a local proxy."""


def apis_url() -> str:
    """Raises `NotDevApisError` when the URL is not on a loopback host: dev's Cloud Run URL answers
    a laptop 403.
    """
    url = os.environ.get("DFO_APIS_URL", DEFAULT_APIS_URL).rstrip("/")
    host = urlsplit(url).hostname or ""
    if host != "localhost":
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise NotDevApisError(
                f"DFO_APIS_URL is {url}; the live surface reads dev only through a local "
                "proxy (`just apis-proxy`, which serves http://localhost:8083)"
            )
    return url


def proxied_host(port: int) -> str | None:
    """`None` when no `cloud-run-proxy` listens on `port`."""
    listening = subprocess.run(
        ["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    for pid in listening:
        command = subprocess.run(
            ["ps", "-o", "command=", "-p", pid], capture_output=True, text=True, check=False
        ).stdout
        if "cloud-run-proxy" in command and (found := _PROXY_HOST.search(command)):
            return found.group(1)
    return None


def check_dev_target(url: str, *, trust_listener: bool = False) -> None:
    """Raises `NotDevApisError` when the listener proxies to a host outside dev, or is no proxy and
    `trust_listener` is false.
    """
    port = urlsplit(url).port or 80
    host = proxied_host(port)
    if host is not None and DEV_HOST_MARK not in host:
        raise NotDevApisError(f"the proxy on port {port} forwards to {host}, which is not dev")
    if host is None and not trust_listener:
        raise NotDevApisError(
            f"no gcloud run services proxy listens on port {port}, so this module cannot tell "
            "which dfo-apis answers there; start `just apis-proxy`, or pass "
            "trust_listener=True for a local dfo-apis you know reads dev"
        )


async def probe_apis(url: str, *, timeout_s: float = PROBE_TIMEOUT_S) -> None:
    """Raises `DevApisUnavailableError` when the read failed or did not identify the control node."""
    try:
        async with httpx2.AsyncClient(timeout=timeout_s) as client:
            answer = await client.get(
                f"{url}{_PROBE_PATH}", params={"id": _PROBE_NODE}, follow_redirects=False
            )
    except httpx2.HTTPError as exc:
        raise DevApisUnavailableError(
            f"dev dfo-apis at {url} did not answer {_PROBE_PATH}: {type(exc).__name__}: {exc}; "
            "restart `just apis-proxy`"
        ) from exc
    if answer.status_code != 200:
        raise DevApisUnavailableError(
            f"dev dfo-apis at {url} answered {answer.status_code} to {_PROBE_PATH}; "
            "check Graph and the dev proxy"
        )
    try:
        node = answer.json()
    except ValueError:
        node = None
    if (
        not isinstance(node, dict)
        or node.get("id") != _PROBE_NODE
        or node.get("kind") != "place"
        or node.get("origin") != "base"
        or not text(node.get("label"))
    ):
        raise DevApisUnavailableError(
            f"dev dfo-apis at {url} did not identify {_PROBE_NODE} on {_PROBE_PATH}"
        )


class ApisWatchdog:
    """Reads the Graph control on `url` every `interval_s` seconds once started.

    When every repeat of a failed read fails, `failure` keeps the last one and the watch stops: the
    run it guards is void from then on.
    """

    def __init__(
        self,
        url: str,
        *,
        interval_s: float = WATCH_INTERVAL_S,
        read_again_s: float = READ_AGAIN_S,
    ) -> None:
        self.url = url
        self.interval_s = interval_s
        self.read_again_s = read_again_s
        self.failure: str | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._watch())

    async def check_now(self) -> None:
        """The watch's last read may be seconds old, so this one attributes a failure to dev before
        anything else is blamed. Raises `DevApisUnavailableError`.
        """
        self.raise_if_down()
        try:
            await self._read()
        except DevApisUnavailableError as exc:
            self.failure = str(exc)
            raise

    async def wait(self) -> None:
        if self._task is not None:
            await self._task

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    def raise_if_down(self) -> None:
        if self.failure is not None:
            raise DevApisUnavailableError(self.failure)

    async def _read(self) -> None:
        for attempt in range(1, READS_BEFORE_DOWN + 1):
            try:
                await probe_apis(self.url)
            except DevApisUnavailableError:
                if attempt == READS_BEFORE_DOWN:
                    raise
                await asyncio.sleep(self.read_again_s)
            else:
                return

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self._read()
            except DevApisUnavailableError as exc:
                self.failure = str(exc)
                return


class LiveSurface:
    """data-mcp and analysis-mcp over dev, each call guarded by `watchdog`.

    `misses` stays empty, since a live surface answers every call.
    """

    def __init__(
        self, *, tools: ParentSurface, watchdog: ApisWatchdog, data_client: Any = None
    ) -> None:
        self.tools = tools
        self.watchdog = watchdog
        self.data_client = data_client
        self.misses: list[str] = []

    async def list_tools(self) -> list[ToolSchema]:
        self.watchdog.raise_if_down()
        return await self.tools.list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        self.watchdog.raise_if_down()
        result = await self.tools.call_tool(op=op, arguments=arguments, on_progress=on_progress)
        self.watchdog.raise_if_down()
        return result

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
        self.watchdog.raise_if_down()
        answer = await graph_resolve(scope)
        self.watchdog.raise_if_down()
        return answer

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]:
        self.watchdog.raise_if_down()
        answer = await graph_describe(dcids)
        self.watchdog.raise_if_down()
        return answer

    async def read_frame(self, ref: FrameRef) -> Frame:
        """Raises `LookupError` when the store has no frame under `ref`, and `DerivedUnread` when
        the exact archived frame could not be read.
        """
        self.watchdog.raise_if_down()
        if ref.spec_id.startswith(OP_SPEC_HASH_PREFIX):
            frame = await _read_archived_frame(ref)
            self.watchdog.raise_if_down()
            return frame
        held = await get_frame_store().get(ref)
        if held is None:
            raise LookupError(f"the store holds no frame under {ref.spec_id}/{ref.content_version}")
        return held[0]

    async def aclose(self) -> None:
        await self.tools.aclose()


async def _read_archived_frame(ref: FrameRef) -> Frame:
    try:
        canonical = await read_saved_frame(data_upstream_client(), ref)
        result = await read_saved_rows(
            canonical,
            deadline=current_call_deadline()
            or CallDeadline.after(data_settings().artifact_fetch_budget_s),
            place_types=False,
        )
    except ApisCallError as exc:
        raise DerivedUnread(
            code=exc.code or "upstream_error",
            retryable=exc.retryable,
            detail=exc.detail or str(exc),
        ) from exc
    body = result.structured_content or {}
    if result.is_error:
        refusal = (result.meta or {}).get(REFUSAL_META_KEY) or body
        raise DerivedUnread(
            code=text(refusal.get("upstream_code")) or text(body.get("code")) or "upstream_error",
            retryable=refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY,
            detail=text(body.get("message")) or "the exact archived rows could not be read",
        )
    if body.get("frame_ref") != canonical.model_dump():
        raise DerivedUnread(
            code=RESPONSE_INVALID,
            retryable=False,
            detail="the archived rows named a different frame from the certified version",
        )
    # The scorer keys on the frame's columns, so read the canonical rows, free of any place-type
    # rendering a chart has.
    held = await get_frame_store().get(canonical)
    if held is None:
        raise DerivedUnread(
            code="upstream_error", retryable=True, detail="the certified frame was not held"
        )
    return held[0]


class FaultWatch:
    """A `LiveSurface` for one stage of one entry that keeps in `faults` each way dev let it down.

    Each stage gets a separate watch, so the record says which stage a fault hit.
    """

    def __init__(self, surface: Any) -> None:
        self._surface = surface
        self.misses: list[str] = getattr(surface, "misses", [])
        self.faults: list[dict[str, str]] = []
        # A later process registers these again before it runs a plan that reads them.
        self.definitions: list[dict[str, Any]] = []

    def reader(self, read: Any) -> Any:
        async def watched(texts: Sequence[str]) -> Any:
            try:
                return await read(texts)
            except Exception as exc:
                self._failed("stated_scope", exc)
                raise

        return watched

    def __getattr__(self, name: str) -> Any:
        return getattr(self._surface, name)

    def _failed(self, what: str, exc: Exception) -> None:
        self.faults.append({"kind": TRANSPORT_FAILURE, "detail": f"{what}: {exc!r}"[:300]})

    async def list_tools(self) -> list[ToolSchema]:
        try:
            return await self._surface.list_tools()
        except DevApisUnavailableError:
            raise
        except Exception as exc:
            self._failed("list_tools", exc)
            raise

    async def resolve_entities(self, scope: Mapping[str, Sequence[str]]) -> Any:
        try:
            return await self._surface.resolve_entities(scope)
        except DevApisUnavailableError:
            raise
        except Exception as exc:
            self._failed("resolve_entities", exc)
            raise

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]:
        try:
            return await self._surface.describe_nodes(dcids)
        except DevApisUnavailableError:
            raise
        except Exception as exc:
            self._failed("describe_nodes", exc)
            raise

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        try:
            result = await self._surface.call_tool(
                op=op, arguments=arguments, on_progress=on_progress
            )
        except DevApisUnavailableError:
            raise
        except Exception as exc:
            self._failed(op, exc)
            raise
        if DEGRADED_FRAME_NOTE in result.text:
            self.faults.append({"kind": DEGRADED_FETCH, "detail": op})
        if result.is_error and tool_refusal_is_dev_fault(result.structured_content):
            self.faults.append({"kind": TRANSIENT_ANSWER, "detail": op})
        elif op == RESOLVE_DEFINITION and not result.is_error:
            self.definitions.append(dict(arguments))
        return result


@asynccontextmanager
async def open_live_surface(
    *, interval_s: float = WATCH_INTERVAL_S, trust_listener: bool = False
) -> AsyncGenerator[LiveSurface]:
    """A `LiveSurface` over dev, its watchdog running for the block.

    It sets `DFO_APIS_URL` to the URL it checked, so the in-process services read the same one. A
    session stays open on each server for the whole block, because a server ends its lifespan, and
    closes the upstream client and the frame store, when its last session closes.
    """
    url = apis_url()
    check_dev_target(url, trust_listener=trust_listener)
    os.environ["DFO_APIS_URL"] = url
    await probe_apis(url)

    deadlines = studio_deadlines(settings=Settings())
    tools = ParentSurface(
        servers=(data_mcp, analysis_mcp),
        executor=child_executor,
        call_timeouts=deadlines.call_timeouts,
        default_call_timeout_s=deadlines.default_call_timeout_s,
        list_timeout_s=deadlines.list_timeout_s,
    )
    watchdog = ApisWatchdog(url, interval_s=interval_s)
    watchdog.start()
    async with Client(data_mcp) as data_client, Client(analysis_mcp):
        surface = LiveSurface(tools=tools, watchdog=watchdog, data_client=data_client)
        try:
            yield surface
        finally:
            await watchdog.stop()
            await surface.aclose()
