"""`common.place_type`: the role columns among a frame's columns, and what they settle
of a pooling verdict."""

from __future__ import annotations

import pytest
from common.place_type import pooling_refused_by_columns, role_columns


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


@pytest.mark.parametrize(
    ("role", "columns", "refused"),
    [
        ("financingRecipient", ("financingRecipient",), True),
        ("financingRecipient", ("financingRecipient", "financingRecipient_type"), True),
        ("financingRecipient", ("financingRecipient", "financingRecipient_party_kind"), None),
        ("observationAbout", ("observationAbout",), False),
        ("observationAbout", ("observationAbout", "observationAbout_type"), None),
        ("flow_kind", ("flow_kind",), False),
    ],
    ids=[
        "party-without-kind",
        "party-with-type-only",
        "party-with-kind",
        "place-without-type",
        "place-with-type",
        "untyped-role",
    ],
)
def test_the_columns_settle_a_pooling_verdict_where_the_engine_reads_no_cell(
    role: str, columns: tuple[str, ...], refused: bool | None
) -> None:
    assert pooling_refused_by_columns(role, columns) is refused
