"""The role words a `run_steps` op takes in place of a column name.

A model names a side of a flow as a user does, "donor" or "recipient", where the frame
names it by its column, `financingProvider` or `financingRecipient`. `ROLE_WORDS` maps
each such word, lower case, to the columns it can name, in the order an op tries them
against the frame's columns. A word that is no key names a column itself.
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
