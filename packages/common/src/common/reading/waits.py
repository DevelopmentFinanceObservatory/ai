"""A wait in words, as a model reads one: "1 second", "45 seconds", "about 15 hours"."""

from __future__ import annotations

import math

# The longest wait stated in seconds, and in minutes; a longer one reads in hours.
_SECONDS_MOST = 120
_MINUTES_MOST = 119


def wait_words(seconds: float) -> str:
    """`seconds` in words, rounded up so a caller never repeats too soon: whole seconds
    up to two minutes, else about so many minutes, or hours from two hours. A wait under
    one second, zero or negative included, reads as "1 second"; a caller with no wait
    to state leaves the sentence out."""
    whole = max(1, math.ceil(seconds))
    if whole <= _SECONDS_MOST:
        return "1 second" if whole == 1 else f"{whole:,} seconds"
    minutes = math.ceil(whole / 60)
    if minutes <= _MINUTES_MOST:
        return f"about {minutes:,} minutes"
    return f"about {math.ceil(minutes / 60):,} hours"
