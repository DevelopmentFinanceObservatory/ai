"""A DAC2A donor-side frame with `financingProvider_party_kind`, `_party_class` and
`_party_whole`, for the tests that sum, rank and divide across donors."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_analysis_engine.vocabulary.place_type import class_column, kind_column, whole_column
from dfo_frame_grammar import Frame

ODA = "dcid:Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
PROVIDER = "financingProvider"
PROVIDER_KINDS = f"{PROVIDER}_party_kind"
PROVIDER_CLASSES = f"{PROVIDER}_party_class"
PROVIDER_WHOLE = f"{PROVIDER}_party_whole"

# A donor's `(kind, class, whole)` cells as apis serves them. A residual's class is `residual`;
# a total holding more than one class has none, which data-mcp writes `untyped`.
OFFICIAL = ("party", "official", "false")
PRIVATE = ("party", "private", "false")
RESIDUAL = ("residual", "residual", "false")
GROUP_TOTAL = ("total", "official", "false")
OFFICIAL_WHOLE = ("total", "official", "true")
PRIVATE_WHOLE = ("total", "private", "true")


def provider_frame(
    donors: Mapping[str, tuple[tuple[str, str, str], float]],
    *,
    years: tuple[str, ...] = ("2021",),
    classes: bool = True,
    role: str = PROVIDER,
    recipient_cells: bool = False,
) -> Frame:
    """ODA to Ethiopia from `donors`, each a `(cells, value)` pair, in every year of `years`.
    `classes=False` leaves out the class column, as a frame minted before it. `role` is the
    origin party role column: IATI's `financingExtender` in place of `financingProvider`."""
    return provider_frame_by_year(
        dict.fromkeys(years, donors), classes=classes, role=role, recipient_cells=recipient_cells
    )


def provider_frame_by_year(
    donors: Mapping[str, Mapping[str, tuple[tuple[str, str, str], float]]],
    *,
    classes: bool = True,
    role: str = PROVIDER,
    recipient_cells: bool = False,
) -> Frame:
    """ODA to Ethiopia from each year's `donors`, each a `(cells, value)` pair."""
    kinds, party_classes, whole_cells = kind_column(role), class_column(role), whole_column(role)
    enrichment = [kinds, *([party_classes] if classes else []), whole_cells]
    recipient = (
        {
            "financingRecipient_party_kind": "party",
            "financingRecipient_party_class": "official",
            "financingRecipient_party_whole": "false",
        }
        if recipient_cells
        else {}
    )
    return Frame.build(
        role_keys=[role, "financingRecipient", *enrichment, *recipient],
        rows=[
            {
                "stat_var": ODA,
                role: donor,
                "financingRecipient": "country/ETH",
                **recipient,
                kinds: kind,
                **({party_classes: party_class} if classes else {}),
                whole_cells: whole,
                "time_period": year,
                "value": value,
                "unit": "USD",
            }
            for year, held in donors.items()
            for donor, ((kind, party_class, whole), value) in held.items()
        ],
    )
