"""`common.place_type` holds its own copy of dfo-spec-kit's party role tables, since the
common package does not depend on the kit. Each table must match the kit's at the pinned
revision, so a role the kit adds (IATI's `financingExtender`) reaches every service."""

from __future__ import annotations

import common.place_type as ours
import dfo_spec_kit.place_type as kit
import pytest


@pytest.mark.parametrize(
    "name", ["FLOW_ROLE_COLUMNS", "PARTY_ROLES", "TYPED_ROLES", "WHOLE_SIDE_POPULATIONS"]
)
def test_the_party_role_tables_match_the_spec_kit(name: str) -> None:
    assert getattr(ours, name) == getattr(kit, name)
