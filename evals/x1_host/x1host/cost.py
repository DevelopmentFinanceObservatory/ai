"""What a run cost, from the tokens its model reported.

Gemini prices are per million tokens at the Standard tier. A request's prompt
count includes its cached tokens, which are charged at the cached rate; thinking is
charged as output. Claude runs report their own `total_cost_usd` at API prices.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# (input, cached input, output and thinking), USD per million tokens.
GEMINI_PRICES = {
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
}


def gemini_cost(usage: Mapping[str, Any], model: str) -> float:
    """The USD a Gemini run's tokens cost."""
    price_in, price_cached, price_out = GEMINI_PRICES[model]
    prompt = (usage.get("prompt_token_count") or 0) + (
        usage.get("tool_use_prompt_token_count") or 0
    )
    cached = usage.get("cached_content_token_count") or 0
    out = (usage.get("candidates_token_count") or 0) + (usage.get("thoughts_token_count") or 0)
    return ((prompt - cached) * price_in + cached * price_cached + out * price_out) / 1e6


def run_cost(host: str, usage: Mapping[str, Any], model: str) -> float | None:
    """The USD a run cost on `host`, `None` when its usage does not say."""
    if host == "gemini":
        return gemini_cost(usage, model)
    value = usage.get("total_cost_usd")
    return float(value) if value is not None else None
