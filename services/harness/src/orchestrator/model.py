"""The Gemini model the orchestrator runs on, kept to the turn's budget, streaming.

`orchestrator_model` builds `harness.gemini_agent.GeminiModel`, Pydantic AI's `GoogleModel`
with its lookalike notes sent in the contents, over a google-genai
client whose streamed call is `harness.gemini_wire.GeminiStream`, as the
planner's is (`planner.model`). That call puts the request in one fixed form,
sends it against the shared prefix cache under the turn's budget, records its
usage and how it ended on the call's span, and sends once more a call Gemini
ended on a function call it could not parse. The orchestrator's stream also
passes answer text on as it arrives, since the user reads it as it streams.
"""

from __future__ import annotations

from google.genai import Client
from harness.gemini_agent import GEMINI_PROFILE, GeminiModel
from harness.gemini_wire import GeminiStream, wrapped_client
from harness.prefix_cache import PrefixCache
from harness.turn_budget import TurnBudget
from pydantic_ai.providers.google import GoogleProvider


def orchestrator_model(
    model_name: str,
    *,
    client: Client,
    budget: TurnBudget | None,
    prefix_cache: PrefixCache | None = None,
) -> GeminiModel:
    """The `GeminiModel` one orchestrator run calls.

    Args:
        model_name: The Gemini model, as google-genai names it.
        client: The google-genai client the calls go through. It is left
            unchanged. The model calls a wrapper over its streamed call.
        budget: The turn's budget, or None to run every call unbounded.
        prefix_cache: The process's shared cache of static prompt prefixes,
            or None to send every request whole.

    Returns:
        A `harness.gemini_agent.GeminiModel` on `GEMINI_PROFILE`, whose
        streamed calls go through a `GeminiStream` that passes text on.
    """
    stream = GeminiStream(
        client=client,
        budget=budget,
        prefix_cache=prefix_cache,
        before_request=None,
        after_response=None,
        role="orchestrator",
        passes_text=True,
    )
    provider = GoogleProvider(client=wrapped_client(client, stream))
    return GeminiModel(model_name, provider=provider, profile=GEMINI_PROFILE)


__all__ = ["orchestrator_model"]
