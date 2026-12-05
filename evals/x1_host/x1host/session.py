"""A plain MCP client session that names itself `dfo-study-client` and records
every call it makes."""

from __future__ import annotations

import hashlib
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import mcp.types as mt
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from x1host.target import auth_headers, check_endpoint
from x1host.trace import (
    CLIENT_NAME,
    CLIENT_VERSION,
    CallRecord,
    compact_json,
    count_tokens,
    refusal_code_from,
    user_agent,
)

CALL_TIMEOUT_S = 120


@dataclass
class Surface:
    """What a model receives on connect."""

    tools: list[dict[str, Any]]
    instructions: str

    def summary(self) -> dict[str, Any]:
        """Tool names and token counts, each tool's declaration hash, and the tools
        whose input schema still holds a `$ref`."""
        return {
            "tool_names": [t["name"] for t in self.tools],
            "tools_list_tokens": count_tokens(compact_json(self.tools)),
            "instructions_tokens": count_tokens(self.instructions),
            "declaration_sha256": {
                t["name"]: hashlib.sha256(compact_json(t).encode()).hexdigest() for t in self.tools
            },
            "schemas_with_ref": [
                t["name"] for t in self.tools if "$ref" in compact_json(t.get("inputSchema") or {})
            ],
        }


def _dump(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True, exclude_none=True)


def result_text(result: mt.CallToolResult) -> str:
    """The text a host hands the model: text blocks, resource links as one line
    each, and the structured content when no text block exists."""
    parts: list[str] = []
    for block in result.content:
        match block:
            case mt.TextContent():
                parts.append(block.text)
            case mt.ResourceLink():
                parts.append(f"[resource_link] {block.uri} {block.name or ''}".rstrip())
            case mt.EmbeddedResource():
                text = getattr(block.resource, "text", None)
                parts.append(text if text is not None else f"[resource] {block.resource.uri}")
            case _:
                parts.append(f"[{block.type} block]")
    if not parts and result.structured_content is not None:
        parts.append(compact_json(result.structured_content))
    return "\n".join(parts)


class Session:
    """One connected MCP session that records every tool call it makes."""

    def __init__(self, client: Client) -> None:
        self._client = client
        self.calls: list[CallRecord] = []

    async def surface(self) -> Surface:
        tools = await self._client.list_tools()
        return Surface(
            tools=[_dump(t) for t in tools], instructions=self._client.instructions or ""
        )

    async def call(self, tool: str, arguments: dict[str, Any]) -> CallRecord:
        start = time.perf_counter()
        try:
            result = await self._client.call_tool_mcp(tool, arguments)
        except Exception as error:  # the model reads any failure as the call's result
            record = CallRecord(
                index=len(self.calls),
                tool=tool,
                arguments=arguments,
                result_text=f"MCP error calling {tool}: {type(error).__name__}: {error}",
                is_error=True,
                refusal_code="mcp_error",
                latency_s=time.perf_counter() - start,
            )
        else:
            text = result_text(result)
            record = CallRecord(
                index=len(self.calls),
                tool=tool,
                arguments=arguments,
                result_text=text,
                is_error=bool(result.is_error),
                refusal_code=refusal_code_from(
                    meta=result.meta,
                    structured=result.structured_content,
                    text=text,
                    is_error=bool(result.is_error),
                ),
                latency_s=time.perf_counter() - start,
                meta=dict(result.meta) if result.meta else None,
            )
        self.calls.append(record)
        return record


@asynccontextmanager
async def connect(endpoint: str, *, host: str) -> AsyncGenerator[Session]:
    """A session on `endpoint` with clientInfo `dfo-study-client` and the bearer a
    dev endpoint needs."""
    check_endpoint(endpoint)
    headers = {"User-Agent": user_agent(host), **auth_headers(endpoint)}
    client = Client(
        StreamableHttpTransport(endpoint, headers=headers),
        client_info=mt.Implementation(name=CLIENT_NAME, version=CLIENT_VERSION),
        timeout=CALL_TIMEOUT_S,
        init_timeout=60,
    )
    async with client:
        yield Session(client)


async def fetch_surface(endpoint: str) -> Surface:
    async with connect(endpoint, host="surface") as session:
        return await session.surface()
