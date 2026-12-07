"""The calendar year a period label falls in."""

from __future__ import annotations


def period_year(label: object) -> int | None:
    """The year a period label falls in (`2025`, `"2025"` or `"2025-06"`), `None` for a
    label naming no year."""
    if isinstance(label, int):
        return label
    text = str(label) if label is not None else ""
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None
