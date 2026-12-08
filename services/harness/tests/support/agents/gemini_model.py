"""Gemini model test doubles: the hanging genai client, the budget builder and constants."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from google.genai import types
from harness.agents.models.gemini_wire import Usage
from harness.cards.plan_card.sentence_tables import StopCode
from harness.turn.budget import TurnBudget
from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from testkit.harness.scripted_genai import Reply, ScriptedGenai

MODEL = "gemini-3.8-flash"


INSTRUCTION = "Plan the user's question."


SCHEMA: dict[str, Any] = {"type": "object", "properties": {"key": {"type": "string"}}}


PARAMETERS = ModelRequestParameters(
    function_tools=[ToolDefinition(name="lookup", parameters_json_schema=SCHEMA, strict=False)]
)


class HangingGenai(ScriptedGenai):
    """A `ScriptedGenai` whose streams wait for ever after `hang_after` chunks,
    as a model does when it stops sending mid-answer."""

    def __init__(self, replies: Sequence[Reply], *, hang_after: int) -> None:
        super().__init__(replies)
        self._hang_after = hang_after

    async def _open(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        stream = await super()._open(model=model, contents=contents, config=config)
        return _hanging(stream, after=self._hang_after)


class VersionedGenai(ScriptedGenai):
    """A `ScriptedGenai` whose chunks report `version` as their model version,
    as Gemini reports a dated version of the model it was sent."""

    def __init__(self, replies: Sequence[Reply], *, version: str) -> None:
        super().__init__(replies)
        self._version = version

    async def _open(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        stream = await super()._open(model=model, contents=contents, config=config)
        return _versioned(stream, version=self._version)


async def _versioned(
    stream: AsyncIterator[types.GenerateContentResponse], *, version: str
) -> AsyncIterator[types.GenerateContentResponse]:
    async for chunk in stream:
        chunk.model_version = version
        yield chunk


async def _hanging(
    stream: AsyncIterator[types.GenerateContentResponse], *, after: int
) -> AsyncIterator[types.GenerateContentResponse]:
    delivered = 0
    async for chunk in stream:
        if delivered == after:
            break
        delivered += 1
        yield chunk
    await asyncio.Event().wait()


def budget_with(**overrides: Any) -> TurnBudget:
    bounds: dict[str, Any] = {
        "model_time_s": 5.0,
        "model_calls_max": 30,
        "wall_s": 600.0,
        "first_chunk_s": 5.0,
    }
    return TurnBudget(**{**bounds, **overrides})


async def pai(model: Model) -> ModelResponse:
    """The planner model's response to one request with one tool."""
    messages = [
        ModelRequest(parts=[UserPromptPart("Total ODA to Ghana?")], instructions=INSTRUCTION)
    ]
    async with model.request_stream(messages, None, PARAMETERS) as stream:
        async for _ in stream:
            pass
    return stream.get()


class After:
    """An `after_response` hook that records its calls and answers with `replace`."""

    def __init__(self, replace: types.Content | None = None) -> None:
        self.calls: list[tuple[StopCode | None, Usage | None]] = []
        self._replace = replace

    def __call__(self, closed_by: StopCode | None, usage: Usage | None) -> types.Content | None:
        self.calls.append((closed_by, usage))
        return self._replace
