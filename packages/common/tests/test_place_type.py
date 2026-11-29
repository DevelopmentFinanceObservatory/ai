"""`common.place_type.role_columns`: the role columns among a frame's columns."""

from __future__ import annotations

from common.place_type import role_columns


def test_role_columns_drop_enrichment_columns() -> None:
    columns = (
        "financingProvider",
        "financingProvider_type",
        "financingProvider_party_kind",
        "financingRecipient",
        "financingRecipient_label",
        "flow_kind",
        "observationAbout_type",
    )

    assert role_columns(columns) == {
        "financingProvider": ("financingProvider_type", "financingProvider_party_kind"),
        "financingRecipient": (),
        "financingRecipient_label": (),
        "flow_kind": (),
        "observationAbout_type": (),
    }
