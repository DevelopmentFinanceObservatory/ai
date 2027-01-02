"""HTTP helpers every apis client in this workspace shares."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Mapping


def retry_pause_s(*, attempt: int, base_s: float, stated_s: float | None = None) -> float | None:
    """Drawn up to `base_s * 2 ** (attempt - 1)`, and no sooner than `stated_s`, the wait the answer
    names. `None` when `stated_s` is longer than that, for the caller to wait.
    """
    longest_s = base_s * 2 ** (attempt - 1)
    pause_s = random.uniform(0, longest_s)
    if stated_s is None:
        return pause_s
    return max(pause_s, stated_s) if stated_s <= longest_s else None


def stated_wait_s(headers: Mapping[str, str]) -> float | None:
    """An HTTP-date reads as `None`, since apis writes delay-seconds."""
    value = headers.get("Retry-After", "").strip()
    return float(value) if value.isdigit() else None


async def default_sleep(seconds: float) -> None:
    """Tests inject a fake instead."""
    await asyncio.sleep(seconds)
