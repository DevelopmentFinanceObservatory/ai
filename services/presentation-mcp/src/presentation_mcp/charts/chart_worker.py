"""The worker process that draws chart images. resvg keeps the GIL while it rasterises, so on the
event loop or a thread it would stall every MCP server and Studio turn of the process.

It is started with `spawn`, since a `fork` would copy threads, asyncio and OpenTelemetry mid-state.
`spawn` runs the parent's `__main__` again, so `harness.cli` must import the harness only when it
runs. The worker reports whether `harness.server` got imported.

Messages cross a socket pair, whose server end is awaited, so that a timeout can end a transfer at
any byte.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import pickle
import resource
import socket
import struct
import sys
from asyncio import StreamReader, StreamWriter
from collections.abc import Callable, Mapping
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

from common.service.lifecycle import LIFECYCLE

from presentation_mcp.charts import chart_image

logger = logging.getLogger(__name__)

_WARM_TIMEOUT_S = 30.0
# How long `stop` waits before it kills the worker.
_STOP_WAIT_S = 5.0
_FRAME_SIZE = struct.Struct("!Q")


class WorkerDiedError(Exception):
    """The worker process exited before it replied."""


class WorkerStoppedError(Exception):
    """`stop` ran before the worker process could start."""


class ChartWorker:
    """One worker process that renders `chart_png`, one render at a time.

    A render that overruns or is cancelled while the worker draws it kills the process, and a
    replacement is warmed. One that times out before its turn kills nothing. Nothing starts a worker
    once `stop` has run.
    """

    def __init__(self, *, timeout_s: float, warm: bool) -> None:
        self._timeout_s = timeout_s
        self._warm = warm
        self._lock: asyncio.Lock | None = None
        self._process: BaseProcess | None = None
        self._streams: tuple[StreamReader, StreamWriter] | None = None
        self._warming: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start and warm the worker, without waiting. Raises `RuntimeError` when it is already
        running.
        """
        if self._lock is not None:
            raise RuntimeError("the chart worker is already running")
        self._lock = asyncio.Lock()
        self._start_warming()

    async def warmed(self) -> None:
        if self._warming is not None:
            await self._warming

    async def stop(self) -> None:
        """Let the worker finish its render, up to `_STOP_WAIT_S` and the process shutdown's
        deadline, then kill it. A render still waiting gets `None`.
        """
        lock, self._lock = self._lock, None
        if lock is None:
            return
        process, streams = self._process, self._streams
        if process is not None and streams is not None:
            # The worker reads the end of the stream after its render, and exits.
            with contextlib.suppress(OSError):
                streams[1].write_eof()
            left_s = LIFECYCLE.deadline() - asyncio.get_running_loop().time()
            await asyncio.to_thread(process.join, max(min(_STOP_WAIT_S, left_s), 0))
            if process.is_alive():
                process.kill()
                await asyncio.to_thread(process.join)
        async with lock:
            self._discard()
        self._warming = None

    async def render(self, envelope: Mapping[str, Any], *, component_id: object) -> bytes | None:
        """`None` also when the render was not done within the timeout, counted from the call, when
        the worker died, or when `stop` came first. An exception of `chart_png` is raised here.
        """
        lock = self._lock
        if lock is None:
            raise RuntimeError("the chart worker is not running")
        try:
            async with asyncio.timeout(self._timeout_s):
                if self._warming is not None:
                    await asyncio.shield(self._warming)
                async with lock:
                    if self._lock is not lock:
                        return None
                    return await self._call(chart_image.chart_png, envelope)
        except TimeoutError:
            logger.warning(
                "the chart of %s took over %gs to draw, so it goes without its image",
                component_id,
                self._timeout_s,
            )
        except WorkerStoppedError:
            pass
        except WorkerDiedError:
            logger.warning(
                "the chart worker died drawing the chart of %s, so it goes without its "
                "image; starting a new worker",
                component_id,
                exc_info=True,
            )
        return None

    async def _call[T, R](self, function: Callable[[T], R], argument: T) -> R:
        """Run `function(argument)` in the worker. Take `_lock` first. A cancelled call kills the
        worker, since the process may still be running it.
        """
        if self._process is None:
            await self._spawn()
        streams = self._streams
        assert streams is not None
        try:
            done, value = await _exchange(*streams, (function, argument))
        except asyncio.CancelledError:
            self._discard()
            self._start_warming()
            raise
        except (EOFError, OSError) as error:
            self._discard()
            self._start_warming()
            raise WorkerDiedError from error
        if not done:
            raise value
        return value

    async def _spawn(self) -> None:
        """Start the worker process. The streams connect first, since that is the one await: the
        process must start in the same step as the check that `stop` has not run.
        """
        lock = self._lock
        context = multiprocessing.get_context("spawn")
        sock, child_sock = socket.socketpair()
        with child_sock:
            try:
                streams = await asyncio.open_connection(sock=sock)
            except BaseException:
                sock.close()
                raise
            try:
                if self._lock is not lock:
                    raise WorkerStoppedError
                process = context.Process(
                    target=_serve, args=(child_sock,), name="chart-worker", daemon=True
                )
                process.start()
            except BaseException:
                streams[1].transport.abort()
                raise
        self._process, self._streams = process, streams

    def _discard(self) -> None:
        """Kill the worker and abort its streams, which drops what they had left to write."""
        process, streams = self._process, self._streams
        self._process = self._streams = None
        if process is not None:
            process.kill()
            process.join()
        if streams is not None:
            streams[1].transport.abort()

    def _start_warming(self) -> None:
        if not self._warm or self._lock is None:
            return
        if self._warming is not None and not self._warming.done():
            return
        self._warming = asyncio.get_running_loop().create_task(self._warm_up(self._lock))

    async def _warm_up(self, lock: asyncio.Lock) -> None:
        async with lock:
            if self._lock is not lock or self._process is not None:
                return
            try:
                async with asyncio.timeout(_WARM_TIMEOUT_S):
                    resident_mb, harness_loaded = await self._call(_warm, None)
            except WorkerStoppedError:
                return
            except Exception:
                logger.warning("the chart worker could not warm up", exc_info=True)
                return
        logger.info(
            "the chart worker is warm: %.0f MB resident, harness.server %s",
            resident_mb,
            "imported" if harness_loaded else "not imported",
        )


def _frame(message: object) -> bytes:
    body = pickle.dumps(message)
    return _FRAME_SIZE.pack(len(body)) + body


async def _exchange(reader: StreamReader, writer: StreamWriter, request: object) -> Any:
    writer.write(_frame(request))
    await writer.drain()
    (size,) = _FRAME_SIZE.unpack(await reader.readexactly(_FRAME_SIZE.size))
    return pickle.loads(await reader.readexactly(size))


def _serve(sock: socket.socket) -> None:
    with sock, sock.makefile("rwb") as stream:
        while True:
            header = stream.read(_FRAME_SIZE.size)
            if len(header) < _FRAME_SIZE.size:
                return
            (size,) = _FRAME_SIZE.unpack(header)
            function, argument = pickle.loads(stream.read(size))
            try:
                reply = (True, function(argument))
            except Exception as error:
                reply = (False, error)
            stream.write(_frame(reply))
            stream.flush()


def _warm(_: None) -> tuple[float, bool]:
    chart_image.warm()
    return _resident_mb(), "harness.server" in sys.modules


def _resident_mb() -> float:
    """On Linux `ru_maxrss` survives the fork before exec, so it would give the parent's peak. On
    macOS it is the worker's peak, in bytes.
    """
    if sys.platform == "linux":
        return _vmrss_mb(Path("/proc/self/status").read_text())
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _vmrss_mb(status: str) -> float:
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 2**10
    raise ValueError("no VmRSS line in the process status")
