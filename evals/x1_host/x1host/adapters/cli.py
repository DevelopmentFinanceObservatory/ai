"""Running a host CLI that prints JSON lines, with a timestamp per event."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import tempfile
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

CASE_TIMEOUT_S = 900


class StopRunError(Exception):
    """Raised by an event handler to end the CLI run early (the call cap)."""


@asynccontextmanager
async def scratch_dir(prefix: str) -> AsyncGenerator[Path]:
    """An empty working directory outside every repository, so no project
    instructions file or MCP config reaches the host."""
    with tempfile.TemporaryDirectory(prefix=prefix) as path:
        yield Path(path)


async def stream_events(
    command: list[str],
    *,
    cwd: Path,
    on_event: Callable[[float, dict[str, Any]], None],
    timeout_s: float = CASE_TIMEOUT_S,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Run `command`, hand each JSON stdout line to `on_event` with its arrival
    time, and return (stop, stderr tail): stop is `exited`, `stopped` when the
    handler raised `StopRunError`, or `timeout`."""
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, **(env or {})},
        start_new_session=True,
        limit=64 * 1024 * 1024,
    )
    assert process.stdout is not None and process.stderr is not None
    stderr_task = asyncio.create_task(process.stderr.read())
    stop = "exited"

    async def read() -> None:
        nonlocal stop
        assert process.stdout is not None
        while line := await process.stdout.readline():
            text = line.decode(errors="replace").strip()
            if not text.startswith("{"):
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                continue
            try:
                on_event(time.perf_counter(), event)
            except StopRunError:
                stop = "stopped"
                return

    try:
        await asyncio.wait_for(read(), timeout=timeout_s)
    except TimeoutError:
        stop = "timeout"
    if process.returncode is None and stop != "exited":
        # The process group is the CLI and any MCP bridge it started; ours alone.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    await process.wait()
    stderr = (await stderr_task).decode(errors="replace")
    return stop, stderr[-2000:]
