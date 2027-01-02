"""The Gemini model an agent runs on, kept to the turn's budget."""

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
    """The `GeminiModel` one agent's run calls. `client` is left unchanged.

    Args:
        budget: The turn's budget, or None to run every call unbounded.
        role: The agent each call's usage is recorded under.
        passes_text: Pass answer text on as it arrives. Left false, every chunk is kept back to
            the call's end.
        after_response: Run on each response the model gave or a bound closed. A stream that
            passes text on takes none.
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
