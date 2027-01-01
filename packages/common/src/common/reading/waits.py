from __future__ import annotations

import math

# The longest wait stated in seconds, and in minutes. A longer one reads in hours.
_SECONDS_MOST = 120
_MINUTES_MOST = 119


def wait_words(seconds: float) -> str:
    """Rounded up, so a caller never repeats too soon. A wait under one second reads as "1 second"."""
    whole = max(1, math.ceil(seconds))
    if whole <= _SECONDS_MOST:
        return "1 second" if whole == 1 else f"{whole:,} seconds"
    minutes = math.ceil(whole / 60)
    if minutes <= _MINUTES_MOST:
        return f"about {minutes:,} minutes"
    return f"about {math.ceil(minutes / 60):,} hours"
