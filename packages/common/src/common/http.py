"""HTTP helpers every apis client in this workspace shares."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Mapping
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


def retry_pause_s(*, attempt: int, base_s: float, stated_s: float | None = None) -> float | None:
    """How long to wait before repeating a request whose `attempt` (from 1) failed, or
    `None` for a request not to repeat in process.

    The wait is drawn up to `base_s * 2 ** (attempt - 1)`. `stated_s` is the wait the
    answer itself names: the repeat comes no sooner, and a wait longer than the longest
    backoff of this attempt is the caller's to keep.
    """
    longest_s = base_s * 2 ** (attempt - 1)
    pause_s = random.uniform(0, longest_s)
    if stated_s is None:
        return pause_s
    return max(pause_s, stated_s) if stated_s <= longest_s else None


def stated_wait_s(headers: Mapping[str, str]) -> float | None:
    """The wait `headers` states in `Retry-After`, in seconds, or `None` when it states none.
    apis writes delay-seconds; an HTTP-date reads as `None`."""
    value = headers.get("Retry-After", "").strip()
    return float(value) if value.isdigit() else None


async def default_sleep(seconds: float) -> None:
    """Real sleep; tests inject a fake to keep backoff assertions fast."""
    await asyncio.sleep(seconds)
