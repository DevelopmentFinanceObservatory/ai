"""The calendar year a period label falls in."""

from __future__ import annotations

import re

_ONE_YEAR = re.compile(r"\d{4}")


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


def states_span(text: str, span: str) -> bool:
    """Whether `text` already states `span`, the words `span_words` gives, so a phrase
    that names its years ("bilateral plus imputed multilateral, 2011 to 2024") takes no
    second window. A span of several years counts anywhere outside a longer number or
    range: "2011 to 2024" is not in "2011 to 20245". One year counts only as the phrase's
    end, after a comma or "in", or alone in brackets ("GDP, 2022", "Disbursements in
    2024", "Flows (2024)"), since a year elsewhere is as often a price base or an
    edition: "GDP per capita (constant 2015 US$)" states no window of 2015."""
    if not span:
        return False
    if _ONE_YEAR.fullmatch(span):
        return re.search(rf"(?:(?:^|,|\bin)\s*{span}|\({span}\))\s*$", text) is not None
    return re.search(rf"(?<!\d){re.escape(span)}(?!\d)", text) is not None
