"""The role words a `run_steps` op takes in place of a column name, in lower case.

Each maps to the columns it can name, in the order an op tries them. A word equal to a column names
that column first.
"""

ROLE_WORDS: dict[str, tuple[str, ...]] = {
    "donor": ("financingProvider",),
    "donors": ("financingProvider",),
    "provider": ("financingProvider",),
    "origin": ("financingProvider",),
    "recipient": ("financingRecipient",),
    "recipients": ("financingRecipient",),
    "destination": ("financingRecipient",),
    "creditor": ("financingProvider", "lender", "creditor"),
    "lender": ("financingProvider", "lender", "creditor"),
    "debtor": ("financingRecipient", "borrower", "debtor", "observationAbout"),
    "borrower": ("financingRecipient", "borrower", "debtor", "observationAbout"),
    "place": ("observationAbout",),
    "country": ("observationAbout", "financingRecipient"),
    "countries": ("observationAbout", "financingRecipient"),
    "sector": ("stat_var_crsPurpose", "crsPurpose"),
    "purpose": ("stat_var_crsPurpose", "crsPurpose"),
    "indicator": ("stat_var",),
}
