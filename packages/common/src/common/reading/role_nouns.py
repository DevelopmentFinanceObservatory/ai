"""The nouns a flow role's members are called by."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES

MEMBER_NOUNS = ("member", "members")

# Used where dfo-apis states no noun on the coverage dimension: a role's own nouns,
# else the nouns of its flow axis (`dfo_analysis_engine.vocabulary.place_type.IDENTITY_KEY_AXES`).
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
    """The singular and plural nouns for the members of role `column`.

    `stated` is the `noun` a coverage dimension carries (`{"singular", "plural"}`);
    dfo-apis words it for the frame's kind of flow (creditors and debtors of debt),
    and it wins. Else creditor and debtor read as themselves, and every other flow
    role by its axis: "provider" on the origin (financingProvider, origin, source and
    the rest), "recipient" on the destination, "place" for observationAbout. A column
    that is no flow role reads as "member" and "members".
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
    """How prose counts `count` residual members of a role on `axis`: lines a source
    publishes for numbers no one party reports. On the destination they read as amounts
    ("25 unallocated amounts"); elsewhere as the role's noun ("1 unspecified creditor"),
    the wording dfo-apis search uses."""
    if axis == "destination":
        return f"{count} unallocated amount{'' if count == 1 else 's'}"
    return f"{count} unspecified {nouns[0] if count == 1 else nouns[1]}"
