"""`dfo_analysis_engine.vocabulary.place_type` holds its own copy of dfo-spec-kit's party role tables,
which every dfo-ai service reads. Each table must match the kit's at the pinned revision, so a
role the kit adds (IATI's `financingExtender`) reaches every service."""

from __future__ import annotations

import dfo_analysis_engine.vocabulary.place_type as engine
import dfo_spec_kit.place_type as kit
import pytest


@pytest.mark.parametrize(
    "name", ["FLOW_ROLE_COLUMNS", "PARTY_ROLES", "TYPED_ROLES", "WHOLE_SIDE_POPULATIONS"]
)
def test_the_party_role_tables_match_the_spec_kit(name: str) -> None:
    assert getattr(engine, name) == getattr(kit, name)
