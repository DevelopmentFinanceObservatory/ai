"""Gemini through google-genai, driving its own MCP loop.

The model gets every tool from `tools/list` as a function declaration, its input
schema with `$defs` inlined (`x1host.schema`), the server instructions in the system
instruction, and each tool result's text as the function response. The model thinks
at `THINKING_LEVEL`, which each run records. Each request's resolved model
(`model_version`) and token counts are recorded.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai import types

from x1host.schema import inline_defs
from x1host.session import connect
from x1host.target import ENV_FILE
from x1host.trace import MAX_CALLS, CaseTrace

DEFAULT_MODEL = "gemini-4-hydrogen"
THINKING_LEVEL = "LOW"
# A model request may take this long before it is sent once more; a second wait that
# long fails the run, so a dropped connection cannot hang a stage.
REQUEST_TIMEOUT_S = 240.0
_USAGE_FIELDS = (
    "prompt_token_count",
    "candidates_token_count",
    "thoughts_token_count",
    "cached_content_token_count",
    "tool_use_prompt_token_count",
)

HOST_PROMPT = (
    "You are a helpful assistant connected to the Development Finance Observatory "
    "through its MCP tools. Answer the user's question with the tools, then reply "
    "in plain text with the answer."
)


def _api_key() -> str:
    """GOOGLE_API_KEY from the environment, else from dfo-ai's .env. Never logged."""
    if key := os.environ.get("GOOGLE_API_KEY"):
        return key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GOOGLE_API_KEY":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("GOOGLE_API_KEY is in neither the environment nor dfo-ai's .env")


def declarations(tools: Sequence[dict[str, Any]]) -> list[types.FunctionDeclaration]:
    """One declaration per tool, its input schema with `$defs` inlined."""
    return [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool.get("description") or "",
            parameters_json_schema=inline_defs(tool.get("inputSchema") or {"type": "object"}),
        )
        for tool in tools
    ]


def add_usage(total: dict[str, Any], response: Any, config: types.GenerateContentConfig) -> None:
    """Add one response's token counts to `total`, count the request, and append the
    model it resolved to under `model_versions` and the thinking level its request
    sent, from `config`, under `thinking_levels`."""
    total.setdefault("model_versions", []).append(getattr(response, "model_version", None))
    thinking = config.thinking_config
    level = thinking.thinking_level if thinking is not None else None
    total.setdefault("thinking_levels", []).append(level.value if level is not None else None)
    total["model_requests"] = total.get("model_requests", 0) + 1
    usage = getattr(response, "usage_metadata", None)
    for name in _USAGE_FIELDS:
        total[name] = total.get(name, 0) + ((getattr(usage, name, None) or 0) if usage else 0)


async def _generate(client: genai.Client, **kwargs: Any) -> types.GenerateContentResponse:
    """`generate_content`, sent once more if it takes longer than `REQUEST_TIMEOUT_S`."""
    try:
        return await asyncio.wait_for(
            client.aio.models.generate_content(**kwargs), REQUEST_TIMEOUT_S
        )
    except TimeoutError:
        return await asyncio.wait_for(
            client.aio.models.generate_content(**kwargs), REQUEST_TIMEOUT_S
        )


def generation_config(
    *, system: str, tools: Sequence[dict[str, Any]]
) -> types.GenerateContentConfig:
    """The config every request of a run sends: `tools` declared up front, no
    automatic function calling, thinking at `THINKING_LEVEL`."""
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=declarations(tools))],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel(THINKING_LEVEL)),
    )


async def run_case(
    *, case_id: str, question: str, endpoint: str, arm: str, model: str = DEFAULT_MODEL
) -> CaseTrace:
    """One run of `question` on `endpoint`, to an answer, the call cap or an error."""
    trace = CaseTrace(
        case_id=case_id, host="gemini", arm=arm, model=model, endpoint=endpoint, question=question
    )
    client = genai.Client(api_key=_api_key())
    usage: dict[str, Any] = {"thinking_level": THINKING_LEVEL}
    start = time.perf_counter()
    session = None
    try:
        async with connect(endpoint, host="gemini") as session:
            surface = await session.surface()
            system = HOST_PROMPT
            if surface.instructions:
                system += "\n\nInstructions from the MCP server:\n" + surface.instructions
            config = generation_config(system=system, tools=surface.tools)
            contents = [types.Content(role="user", parts=[types.Part(text=question)])]
            while True:
                response = await _generate(client, model=model, contents=contents, config=config)
                add_usage(usage, response, config)
                calls = response.function_calls or []
                if not calls:
                    trace.answer = response.text or ""
                    trace.stop_reason = "answered"
                    break
                if response.candidates and response.candidates[0].content is not None:
                    # Kept whole, so the thought signatures go back with the calls.
                    contents.append(response.candidates[0].content)
                parts: list[types.Part] = []
                for call in calls:
                    if len(session.calls) >= MAX_CALLS:
                        break
                    record = await session.call(call.name or "", dict(call.args or {}))
                    key = "error" if record.is_error else "result"
                    parts.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call.id, name=call.name, response={key: record.result_text}
                            )
                        )
                    )
                contents.append(types.Content(role="user", parts=parts))
                if len(session.calls) >= MAX_CALLS:
                    # One last turn with tools off, so the reply at the cap is scored too.
                    closing = config.model_copy(
                        update={
                            "tool_config": types.ToolConfig(
                                function_calling_config=types.FunctionCallingConfig(
                                    mode=types.FunctionCallingConfigMode.NONE
                                )
                            )
                        }
                    )
                    final = await _generate(client, model=model, contents=contents, config=closing)
                    add_usage(usage, final, closing)
                    trace.answer = final.text or ""
                    trace.stop_reason = "call_cap"
                    break
    except Exception as error:  # recorded on the trace; voids.void_reason reads it
        trace.stop_reason = "error"
        trace.error = f"{type(error).__name__}: {error}"[:2000]
    if session is not None:
        trace.calls = session.calls
    trace.usage = usage
    trace.wall_s = time.perf_counter() - start
    return trace
