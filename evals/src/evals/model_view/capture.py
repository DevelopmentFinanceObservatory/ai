"""Drive journeys through `/mcp/` as each client profile connects, recording every call."""

from __future__ import annotations

import base64
import os
import sys
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from fastmcp.apps import UI_EXTENSION_ID
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client

from evals.model_view import extract
from evals.model_view.journeys import Journey, MissingReferenceError, Step, resolve
from evals.model_view.record import Call, block_record

# Long enough for a cold search and a chart write against a local stack.
_TIMEOUT_S = 300.0
# What Claude.ai lists under the MCP Apps extension.
_VIEW_MIME_TYPES = ["text/html;profile=mcp-app"]


@dataclass(frozen=True, kw_only=True)
class Profile:
    """How a client connects: its protocol revision and whether it declares the MCP
    Apps extension. Output differs by profile only through the chart reply.

    Attributes:
        name: `declared` (Claude.ai), `undeclared` (Claude Code CLI) or `unknown`.
        modern: Whether the client speaks 2026-07-28 (`server/discover`, capabilities on
            every request) or 2025-11-25 (`initialize`, whose capabilities the
            stateless `/mcp/` never sees).
        ui_extension: Whether the client declares the MCP Apps extension.
    """

    name: str
    modern: bool
    ui_extension: bool


PROFILES = {
    "declared": Profile(name="declared", modern=True, ui_extension=True),
    "undeclared": Profile(name="undeclared", modern=True, ui_extension=False),
    "unknown": Profile(name="unknown", modern=False, ui_extension=False),
}


@dataclass(kw_only=True)
class Capture:
    """One run's server surface and calls."""

    run: str
    url: str
    profiles: list[str]
    instructions: str | None
    tools: list[dict[str, Any]]
    calls: list[Call]
    failures: list[str]


def token() -> str:
    """The bearer `MCP_API_TOKEN` holds.

    Raises:
        SystemExit: The variable is unset.
    """
    value = os.environ.get("MCP_API_TOKEN")
    if not value:
        raise SystemExit("MCP_API_TOKEN is unset; load the repo's .env (uv run --env-file .env)")
    return value


@asynccontextmanager
async def connect(url: str, *, bearer: str, run: str, profile: Profile) -> AsyncGenerator[Any]:
    """A session on `<url>/mcp/` connected as `profile`, yielding `(session, instructions)`."""
    headers = {"Authorization": f"Bearer {bearer}", "x-dfo-caller": f"key:model-view-{run}"}
    extensions = (
        {UI_EXTENSION_ID: {"mimeTypes": _VIEW_MIME_TYPES}} if profile.ui_extension else None
    )
    async with (
        httpx2.AsyncClient(headers=headers, timeout=_TIMEOUT_S) as http,
        streamable_http_client(f"{url.rstrip('/')}/mcp/", http_client=http) as streams,
        ClientSession(
            streams[0], streams[1], read_timeout_seconds=_TIMEOUT_S, extensions=extensions
        ) as session,
    ):
        result = await (session.discover() if profile.modern else session.initialize())
        yield session, result.instructions


async def capture(
    *,
    url: str,
    journeys: Sequence[Journey],
    profiles: Sequence[str],
    out: Path,
    run: str,
) -> Capture:
    """Run `journeys` under the first of `profiles` in full, and each step that draws a
    chart again under the rest, reading references from the first profile's results.
    Image blocks are written to `out/images/`."""
    bearer = token()
    first, *others = [PROFILES[name] for name in profiles]
    calls: list[Call] = []
    async with connect(url, bearer=bearer, run=run, profile=first) as (session, instructions):
        listed = await session.list_tools()
        tools = [
            tool.model_dump(by_alias=True, mode="json", exclude_none=True) for tool in listed.tools
        ]
        results: dict[str, dict[str, dict[str, Any]]] = {}
        for journey in journeys:
            handles = results.setdefault(journey.name, {})
            for step in journey.steps:
                call = await _call(
                    session, journey=journey, step=step, profile=first, results=handles
                )
                calls.append(call)
                if call.status == "not_run":
                    break
                handles[step.id] = call.handles
    for profile in others:
        async with connect(url, bearer=bearer, run=run, profile=profile) as (session, _):
            for journey in journeys:
                for step in (step for step in journey.steps if step.draws_chart):
                    handles = results.get(journey.name, {})
                    call = await _call(
                        session, journey=journey, step=step, profile=profile, results=handles
                    )
                    calls.append(call)
    _write_images(calls, out / "images")
    failures = failures_of(calls)
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return Capture(
        run=run,
        url=url,
        profiles=list(profiles),
        instructions=instructions,
        tools=tools,
        calls=calls,
        failures=failures,
    )


def failures_of(calls: Sequence[Call]) -> list[str]:
    """Each call, under any profile, that did not answer: a protocol error, or a step not
    run for a missing reference. A refusal is an answer."""
    return [
        f"{call.journey}/{call.step} ({call.profile}): {call.status}: {call.error}"
        for call in calls
        if call.status in ("protocol_error", "not_run")
    ]


async def _call(
    session: ClientSession,
    *,
    journey: Journey,
    step: Step,
    profile: Profile,
    results: dict[str, dict[str, Any]],
) -> Call:
    try:
        args = resolve(step.args, results)
    except MissingReferenceError as error:
        return Call(
            journey=journey.name,
            step=step.id,
            profile=profile.name,
            tool=step.tool,
            args=step.args,
            note=step.note,
            status="not_run",
            error=str(error),
        )
    call = Call(
        journey=journey.name,
        step=step.id,
        profile=profile.name,
        tool=step.tool,
        args=args,
        note=step.note,
    )
    started = time.perf_counter()
    try:
        result = await session.call_tool(step.tool, args)
    except MCPError as error:
        call.status, call.error = "protocol_error", f"{error.code}: {error.message}"
    else:
        call.status = "refused" if result.is_error else "ok"
        call.content = [block_record(block) for block in result.content]
        call.structured_content = result.structured_content
        call.meta = result.meta
    call.elapsed_ms = round((time.perf_counter() - started) * 1000)
    found = extract.handles(call)
    call.handles = {key: value for key, (value, _) in found.items()}
    call.handle_sources = {key: source for key, (_, source) in found.items()}
    call.id_checks = extract.id_checks(call)
    return call


def _write_images(calls: Sequence[Call], directory: Path) -> None:
    for call in calls:
        for index, block in enumerate(call.content):
            data = block.pop("data", None)
            if data is None:
                continue
            directory.mkdir(parents=True, exist_ok=True)
            extension = str(block.get("mimeType", "application/octet-stream")).rsplit("/", 1)[-1]
            path = directory / f"{call.journey}-{call.step}-{call.profile}-{index}.{extension}"
            path.write_bytes(base64.b64decode(data))
            block["file"] = str(path.relative_to(directory.parent))
