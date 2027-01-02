from __future__ import annotations

from collections.abc import Mapping

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES

MEMBER_NOUNS = ("member", "members")

# Used where dfo-apis states no noun on the coverage dimension.
_ROLE_NOUNS: dict[str, tuple[str, str]] = {
    "creditor": ("creditor", "creditors"),
    "debtor": ("debtor", "debtors"),
}
_AXIS_NOUNS: dict[str, tuple[str, str]] = {
    "origin": ("provider", "providers"),
    "destination": ("recipient", "recipients"),
    "place": ("place", "places"),
}


def role_nouns(column: str | None, stated: object = None) -> tuple[str, str]:
    """`stated`, the coverage dimension's `noun`, wins, since dfo-apis words it for the kind of
    flow.
    """
    if isinstance(stated, Mapping):
        singular, plural = stated.get("singular"), stated.get("plural")
        if isinstance(singular, str) and singular and isinstance(plural, str) and plural:
            return singular, plural
    if column in _ROLE_NOUNS:
        return _ROLE_NOUNS[column]
    axis = IDENTITY_KEY_AXES.get(column or "")
    return _AXIS_NOUNS.get(axis or "", MEMBER_NOUNS)


def residual_members_text(axis: str | None, count: int, nouns: tuple[str, str]) -> str:
    """Lines a source publishes for numbers no one party reports. Worded as dfo-apis search does."""
    if axis == "destination":
        return f"{count} unallocated amount{'' if count == 1 else 's'}"
    return f"{count} unspecified {nouns[0] if count == 1 else nouns[1]}"
