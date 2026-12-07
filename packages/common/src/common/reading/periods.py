"""The calendar year a period label falls in."""

from __future__ import annotations


def period_year(label: object) -> int | None:
    """The year a period label falls in (`2025`, `"2025"` or `"2025-06"`), `None` for a
    label naming no year."""
    if isinstance(label, int):
        return label
    text = str(label) if label is not None else ""
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None


def span_words(start: object, end: object) -> str:
    """The years a read spans as words: "2015 to 2022", "2024" for one year, "since 2000"
    or "through 2010" for one open end, empty for neither. Each end is a period label
    (`period_year`)."""
    first, last = period_year(start), period_year(end)
    if first is not None and last is not None:
        return str(first) if first == last else f"{first} to {last}"
    if first is not None:
        return f"since {first}"
    if last is not None:
        return f"through {last}"
    return ""
