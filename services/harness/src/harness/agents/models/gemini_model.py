"""The Gemini model an agent runs on, kept to the turn's budget.

`gemini_model` builds `harness.agents.models.gemini_agent.GeminiModel`, Pydantic AI's
`GoogleModel` with its lookalike notes sent in the contents, over a google-genai
client whose streamed call is `harness.agents.models.gemini_wire.GeminiStream`. That
call puts the request in one fixed form, sends it under the turn's budget, records
its usage and how it ended on the call's span, and sends once more a call Gemini
ended on a function call it could not parse. A call whose first chunk comes too
late goes to the budget's fallback model, as does the rest of the request
(`GeminiModel.request_stream`). The planner adds its `before_request`
and `after_response` hooks; the orchestrator's stream passes answer text on as it
arrives, since the user reads it as it streams.
"""

from __future__ import annotations

from google.genai import Client
from pydantic_ai.providers.google import GoogleProvider

from harness.agents.models.gemini_agent import GEMINI_PROFILE, GeminiModel
from harness.agents.models.gemini_wire import (
    AfterResponse,
    BeforeRequest,
    GeminiStream,
    wrapped_client,
)
from harness.pipeline.surface.context import ModelRole
from harness.turn.budget import TurnBudget


def gemini_model(
    model_name: str,
    *,
    client: Client,
    budget: TurnBudget | None,
    role: ModelRole,
    passes_text: bool = False,
    before_request: BeforeRequest | None = None,
    after_response: AfterResponse | None = None,
) -> GeminiModel:
    """The `GeminiModel` one agent's run calls.

    Args:
        model_name: The Gemini model, as google-genai names it.
        client: The google-genai client the model's calls go through. It is
            left unchanged; the model calls a wrapper over its streamed call.
        budget: The turn's budget, or None to run every call unbounded.
        role: The agent each call's usage is recorded under
            (`harness.pipeline.surface.context.note_model_usage`).
        passes_text: Pass answer text on as it arrives. Left false, every chunk
            is held to the call's end.
        before_request: Run before each request (`BeforeRequest`).
        after_response: Run on each response the model gave or a bound
            closed (`AfterResponse`). A stream that passes text on takes none.

    Returns:
        A `GeminiModel` on `GEMINI_PROFILE`, the profile
        `harness.agents.models.gemini_wire.in_canonical_form` expects, whose
        streamed calls go through `GeminiStream`. When `budget` names a
        fallback model, a sibling `GeminiModel` for it on the same stream
        takes the calls once the request is on the fallback.
    """
    stream = GeminiStream(
        client=client,
        budget=budget,
        before_request=before_request,
        after_response=after_response,
        role=role,
        passes_text=passes_text,
    )
    provider = GoogleProvider(client=wrapped_client(client, stream))
    fallback = (
        GeminiModel(budget.fallback_model, provider=provider, profile=GEMINI_PROFILE)
        if budget is not None and budget.fallback_model is not None
        else None
    )
    return GeminiModel(
        model_name, provider=provider, profile=GEMINI_PROFILE, budget=budget, fallback=fallback
    )


__all__ = ["gemini_model"]
