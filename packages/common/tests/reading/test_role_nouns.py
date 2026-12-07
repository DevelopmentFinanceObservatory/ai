"""`common.reading.role_nouns`."""

from __future__ import annotations

import pytest
from common.reading.role_nouns import role_nouns


@pytest.mark.parametrize(
    ("column", "stated", "nouns"),
    [
        ("financingProvider", None, ("provider", "providers")),
        ("financingExtender", None, ("provider", "providers")),
        ("financingRecipient", None, ("recipient", "recipients")),
        ("observationAbout", None, ("place", "places")),
        ("origin", None, ("provider", "providers")),
        ("provider", None, ("provider", "providers")),
        ("source", None, ("provider", "providers")),
        ("destination", None, ("recipient", "recipients")),
        ("recipient", None, ("recipient", "recipients")),
        ("target", None, ("recipient", "recipients")),
        ("creditor", None, ("creditor", "creditors")),
        ("debtor", None, ("debtor", "debtors")),
        ("sector", None, ("member", "members")),
        (
            "financingProvider",
            {"singular": "creditor", "plural": "creditors"},
            ("creditor", "creditors"),
        ),
        ("financingProvider", {"singular": "creditor"}, ("provider", "providers")),
        (None, {"singular": "debtor", "plural": "debtors"}, ("debtor", "debtors")),
    ],
)
def test_role_nouns(column: str | None, stated: object, nouns: tuple[str, str]) -> None:
    assert role_nouns(column, stated) == nouns
