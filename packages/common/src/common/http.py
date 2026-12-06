"""HTTP helpers every apis client in this workspace shares."""

from __future__ import annotations

import asyncio
import json
from typing import Any


def parse_problem_json(body: bytes) -> dict[str, Any] | None:
    """Parse `body` as an apis service problem document, ignoring `Content-Type`.

    Returns `None` unless `retryable` is present as a real bool, which is what
    separates an apis service problem (`dfo_platform.problem.ProblemDetails`) from a
    proxy's `{"error": "unavailable"}` on the same status. `isinstance` rather than
    truthiness, since `isinstance(True, int)` would admit `retryable: 1`.
    """
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if not isinstance(parsed.get("retryable"), bool):
        return None
    return parsed


async def default_sleep(seconds: float) -> None:
    """Real sleep; tests inject a fake to keep backoff assertions fast."""
    await asyncio.sleep(seconds)
