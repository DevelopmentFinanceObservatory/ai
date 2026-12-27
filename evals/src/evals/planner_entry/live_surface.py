"""A read-only surface over deployed dev, for translating and running a plan live.

`open_live_surface` serves data-mcp and analysis-mcp in process
(`data_mcp.server.mcp`, `analysis_mcp.server.mcp`) through the harness's own
`harness.pipeline.surface.parent.ParentSurface`, with the call deadlines the served
harness uses (`harness.agents.host.surface.studio_deadlines`). Both services reach dfo-apis at
`DFO_APIS_URL`, which has to be a loopback address: dev's Cloud Run service answers
a laptop only through `just apis-proxy` (`gcloud run services proxy dfo-dev-apis`).
The process listening there has to be that proxy to a `dfo-dev-` host, so a run
never reads prod; a local dfo-apis, whose upstreams this module cannot see, is let
through only with `trust_listener=True`.

The proxy can stop forwarding mid-run with no error of its own, after which every
call answers a polite refusal and a scored run looks like a planner fault.
`ApisWatchdog` reads the Kenya node through v2 Graph every `WATCH_INTERVAL_S` seconds. A
failed read is read again up to `READS_BEFORE_DOWN` times, `READ_AGAIN_S` seconds
apart, and once every read fails `LiveSurface` raises `DevApisUnavailableError`
before and after every call, so a run stops loudly instead of recording void results.
One slow Graph read under load leaves the run going.

Each in-process server runs its lifespan once for every session open on it, and
ends it when the last one closes, closing the upstream client, the definition store
and the frame store every call shares. `ParentSurface` calls the servers' tools
directly and opens no session, so `open_live_surface` holds a session on each
server for its whole block, which keeps their lifespans and stores up.
`LiveSurface.data_client` is that data-mcp session, for calls that send request
`_meta`, such as a search with its context.

`LiveSurface` answers as `entry.TranslationCalls` does (`list_tools`, `call_tool`,
`resolve_entities`, `describe_nodes`, `misses`), so production's translation runs on
it, and as the executor's `ToolSurface`. `read_frame` reads a run's result frame: a
derived (`ops_`) frame through the archived pair's certified v2 version, and any
other from the process's materialisation store, where `get_data` put it.

Nothing here writes to dev beyond what a served plan's run writes: searches, mints
of the definitions a plan names, and analysis frames.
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

# The data-mcp op that registers a definition in the server's store.
RESOLVE_DEFINITION = "resolve_definition"
# What `just apis-proxy` serves dev's dfo-apis on.
DEFAULT_APIS_URL = "http://localhost:8083"
WATCH_INTERVAL_S = 30.0
PROBE_TIMEOUT_S = 10.0
_PROBE_PATH = "/v2/graph/node/detail"
_PROBE_NODE = "country/KEN"
READS_BEFORE_DOWN = 3
READ_AGAIN_S = 5.0
# The host every dev Cloud Run service is named under.
DEV_HOST_MARK = "dfo-dev-"

_PROXY_HOST = re.compile(r"-host\s+(\S+)")


class DevApisUnavailableError(RuntimeError):
    """Dev's dfo-apis does not answer at the URL the surface reads, or stopped
    answering during the run."""


class NotDevApisError(RuntimeError):
    """The URL the surface would read is not dev's dfo-apis behind a local proxy."""


def apis_url() -> str:
    """`DFO_APIS_URL`, or `DEFAULT_APIS_URL` when unset, without a trailing slash.

    Raises:
        NotDevApisError: The URL is not on a loopback host, such as the Cloud Run
            URL `.env` holds, which answers a laptop 403.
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
    """The `-host` a `cloud-run-proxy` listening on `port` forwards to, or `None`
    when no such proxy listens there."""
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
    """Refuse a `url` whose listener is not a proxy to a dev host.

    Raises:
        NotDevApisError: A proxy listens on `url`'s port and forwards to a host
            outside dev, or something other than a proxy listens there and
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
    """Read the Graph node the live eval can resolve without running a plan.

    Raises:
        DevApisUnavailableError: The read failed or could not identify the control node.
    """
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
    """Reads the Graph control on `url` every `interval_s` seconds once started. A failed read
    is read again up to `READS_BEFORE_DOWN` times in all, `read_again_s` seconds
    apart; when every one fails, the last failure is kept in `failure` and the watch
    stops: the run it guards is void from then on."""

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
        """Reads the Graph control now, so a failure is attributed to dev before it is attributed
        to anything else: the last read of the watch may be seconds old.

        Raises:
            DevApisUnavailableError: A read has failed since the watch started, or
                this one fails.
        """
        self.raise_if_down()
        try:
            await self._read()
        except DevApisUnavailableError as exc:
            self.failure = str(exc)
            raise

    async def wait(self) -> None:
        """Returns once the watch has stopped on a failed read."""
        if self._task is not None:
            await self._task

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    def raise_if_down(self) -> None:
        """Raises:
        DevApisUnavailableError: A read has failed since the watch started.
        """
        if self.failure is not None:
            raise DevApisUnavailableError(self.failure)

    async def _read(self) -> None:
        """Reads the Graph control until it answers, at most `READS_BEFORE_DOWN` times.

        Raises:
            DevApisUnavailableError: Every read failed; the last failure.
        """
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

    `misses` stays empty: a live surface answers every call, as `entry.EntryRun`
    reads it of a recorded one.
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
        """The graph's resolve door, as the served translation calls it."""
        self.watchdog.raise_if_down()
        answer = await graph_resolve(scope)
        self.watchdog.raise_if_down()
        return answer

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]:
        """The graph's node door, as the served translation calls it."""
        self.watchdog.raise_if_down()
        answer = await graph_describe(dcids)
        self.watchdog.raise_if_down()
        return answer

    async def read_frame(self, ref: FrameRef) -> Frame:
        """The rows of the frame `ref` names.

        Raises:
            LookupError: The process's store holds no frame under `ref`.
            DerivedUnread: The exact archived frame could not be read.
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
    # The scorer keys on the frame's columns. Read the canonical rows under the
    # certified version, independent of any place-type rendering held by a chart.
    held = await get_frame_store().get(canonical)
    if held is None:
        raise DerivedUnread(
            code="upstream_error", retryable=True, detail="the certified frame was not held"
        )
    return held[0]


class FaultWatch:
    """A `LiveSurface` for one stage of one entry that passes every call to it and keeps
    in `faults` each way dev let the stage down (`attribution.observed_fault`): a call
    that raised (a failed call or a timeout, as `ParentSurface` raises one), an
    answer carrying the note that a frame was not fetched (`DEGRADED_FRAME_NOTE`), and
    a refusal that says to retry after a delay. Each stage gets a watch of its own,
    so the record says which stage a fault hit."""

    def __init__(self, surface: Any) -> None:
        self._surface = surface
        self.misses: list[str] = getattr(surface, "misses", [])
        self.faults: list[dict[str, str]] = []
        # The arguments of each definition the stage registered (`RESOLVE_DEFINITION`),
        # which a later process registers again before it runs a plan that reads them.
        self.definitions: list[dict[str, Any]] = []

    def reader(self, read: Any) -> Any:
        """`read`, a reader of dev that is no tool call (`StatedScopeReader`), noting
        what it raises."""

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


def require_native_readers() -> None:
    """Check the selected generation and its refresh grant before any live call."""
    if not data_settings().api_readers.native:
        raise RuntimeError(
            "Live planner evaluation requires native readers. Set V2_GRAPH_ENABLED, "
            "V2_COMPONENTS_ENABLED and V2_PRESENTATION_ENABLED to true."
        )


@asynccontextmanager
async def open_live_surface(
    *, interval_s: float = WATCH_INTERVAL_S, trust_listener: bool = False
) -> AsyncGenerator[LiveSurface]:
    """A `LiveSurface` over dev, its watchdog running for the block.

    Sets `DFO_APIS_URL` to the URL it checked, so the services it serves in process
    read the same one, whichever default they hold.

    Raises:
        NotDevApisError: As `apis_url` and `check_dev_target`.
        DevApisUnavailableError: Dev's dfo-apis does not answer.
    """
    url = apis_url()
    check_dev_target(url, trust_listener=trust_listener)
    os.environ["DFO_APIS_URL"] = url
    require_native_readers()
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
