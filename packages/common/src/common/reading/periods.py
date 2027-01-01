from __future__ import annotations

import re

_ONE_YEAR = re.compile(r"\d{4}")


def period_year(label: object) -> int | None:
    """`None` for a label naming no year."""
    if isinstance(label, int):
        return label
    text = str(label) if label is not None else ""
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None


def span_words(start: object, end: object) -> str:
    """Such as "2015 to 2022", "2024", "since 2000" or "through 2010". Empty for no end."""
    first, last = period_year(start), period_year(end)
    if first is not None and last is not None:
        return str(first) if first == last else f"{first} to {last}"
    if first is not None:
        return f"since {first}"
    if last is not None:
        return f"through {last}"
    return ""


def states_span(text: str, span: str) -> bool:
    """Whether `text` already states `span`, so that it takes no second window.

    One year counts only at the end after a comma or "in", or alone in brackets, since a year
    elsewhere is as often a price base or an edition: "GDP per capita (constant 2015 US$)".
    """
    if not span:
        return False
    if _ONE_YEAR.fullmatch(span):
        return re.search(rf"(?:(?:^|,|\bin)\s*{span}|\({span}\))\s*$", text) is not None
    return re.search(rf"(?<!\d){re.escape(span)}(?!\d)", text) is not None
