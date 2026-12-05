"""Claude through `claude -p`, read from `--output-format stream-json`.

Claude Code runs the MCP loop itself with only `ToolSearch` as a built-in, so it
loads MCP definitions on demand, as its hosts do. Its client names itself
`claude-code`; the User-Agent in the MCP config carries the `dfo-study-client`
token, and a deployed dev endpoint also gets the bearer `x1host.target.auth_headers`
reads. The model each run resolves to is recorded under `usage["model_resolved"]`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from x1host.adapters.cli import StopRunError, scratch_dir, stream_events
from x1host.target import auth_headers, check_endpoint
from x1host.trace import MAX_CALLS, CallRecord, CaseTrace, refusal_code_from, user_agent

DEFAULT_MODEL = "claude-sonnet-5-5"
# The Claude Code CLI's own thinking setting: the run sends no effort or thinking flag.
THINKING_LEVEL = "default"
HOST = "claude-deferred"
SERVER = "dfo"
PREFIX = f"mcp__{SERVER}__"

HOST_PROMPT = (
    "You are answering a question for a user with the Development Finance Observatory "
    "MCP tools. Answer with the tools, then reply in plain text with the answer."
)


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, dict):
                parts.append(f"[{block.get('type', 'unknown')} block]")
        return "\n".join(parts)
    return json.dumps(content)


def mcp_config(endpoint: str) -> dict[str, Any]:
    """The `--mcp-config` body: one HTTP server at `endpoint`, sending the study
    User-Agent and, for deployed dev, the bearer its `/mcp/` answers 401 without."""
    headers = {"User-Agent": user_agent(HOST), **auth_headers(endpoint)}
    return {"mcpServers": {SERVER: {"type": "http", "url": endpoint, "headers": headers}}}


def _command(*, question: str, model: str, config: Path) -> list[str]:
    return [
        "claude",
        "-p",
        question,
        "--model",
        model,
        "--mcp-config",
        str(config),
        "--strict-mcp-config",
        "--tools",
        "ToolSearch",
        "--allowedTools",
        f"mcp__{SERVER}",
        "--setting-sources",
        "",
        "--append-system-prompt",
        HOST_PROMPT,
        "--no-session-persistence",
        "--output-format",
        "stream-json",
        "--verbose",
        "--max-turns",
        str(MAX_CALLS + 10),
    ]


async def run_case(
    *, case_id: str, question: str, endpoint: str, arm: str, model: str = DEFAULT_MODEL
) -> CaseTrace:
    """One run of `question` on `endpoint`, to an answer, the call cap or an error."""
    check_endpoint(endpoint)
    trace = CaseTrace(
        case_id=case_id, host=HOST, arm=arm, model=model, endpoint=endpoint, question=question
    )
    pending: dict[str, tuple[str, dict[str, Any], float]] = {}
    usage: dict[str, Any] = {"thinking_level": THINKING_LEVEL}

    def on_event(now: float, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            usage["model_resolved"] = event.get("model")
            usage["init_tools"] = event.get("tools")
        elif kind == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                if not name.startswith(PREFIX):
                    trace.host_calls.append({"tool": name, "arguments": block.get("input")})
                    continue
                if len(trace.calls) + len(pending) >= MAX_CALLS:
                    trace.stop_reason = "call_cap"
                    raise StopRunError
                pending[block["id"]] = (name.removeprefix(PREFIX), block.get("input") or {}, now)
        elif kind == "user":
            content = event.get("message", {}).get("content", [])
            for block in content if isinstance(content, list) else []:
                if block.get("type") != "tool_result" or block.get("tool_use_id") not in pending:
                    continue
                tool, arguments, started = pending.pop(block["tool_use_id"])
                text = _result_text(block.get("content"))
                is_error = bool(block.get("is_error"))
                trace.calls.append(
                    CallRecord(
                        index=len(trace.calls),
                        tool=tool,
                        arguments=arguments,
                        result_text=text,
                        is_error=is_error,
                        refusal_code=refusal_code_from(
                            meta=None, structured=None, text=text, is_error=is_error
                        ),
                        latency_s=now - started,
                    )
                )
        elif kind == "result":
            trace.answer = event.get("result") or ""
            trace.stop_reason = "answered" if event.get("subtype") == "success" else "error"
            if trace.stop_reason == "error":
                trace.error = event.get("subtype")
            usage.update(
                {
                    "usage": event.get("usage"),
                    "num_turns": event.get("num_turns"),
                    "total_cost_usd": event.get("total_cost_usd"),
                    "duration_api_ms": event.get("duration_api_ms"),
                }
            )

    start = time.perf_counter()
    async with scratch_dir("dfo-x1-claude-") as cwd:
        config = cwd / "mcp.json"
        config.write_text(json.dumps(mcp_config(endpoint)))
        stop, stderr = await stream_events(
            _command(question=question, model=model, config=config), cwd=cwd, on_event=on_event
        )
    if stop == "timeout":
        trace.stop_reason = "timeout"
    if trace.stop_reason == "error" and not trace.error:
        trace.error = stderr or "claude exited without a result event"
    trace.usage = usage
    trace.wall_s = time.perf_counter() - start
    return trace
