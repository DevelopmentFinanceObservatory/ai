"""`common.apis.identity_view` against dfo-apis: each version 2 contract vector reads as
the engine form dfo-apis' `engine_definition` expands it to (`testkit.identity_v2`)."""

from __future__ import annotations

import pytest
from common.apis.identity_view import engine_view, identity_window, with_window
from testkit import identity_v2


@pytest.mark.parametrize("name", identity_v2.engine_names())
def test_a_version_2_vector_reads_as_dfo_apis_expands_it(name: str) -> None:
    assert engine_view(identity_v2.vector(name)) == identity_v2.engine_form(name)


def test_every_definition_vector_has_its_engine_form() -> None:
    definitions = {
        name for name in identity_v2.vector_names() if "steps" not in identity_v2.vector(name)
    }

    assert set(identity_v2.engine_names()) == definitions


def test_a_version_1_identity_is_its_own_view() -> None:
    identity = {"identity_version": "spec1", "entities": {"origin": ["country/FRA"]}}

    assert engine_view(identity) is identity


def test_a_version_2_window_written_back_reads_the_same() -> None:
    identity = identity_v2.vector("conversion-and-window")
    window = identity_window(identity)
    assert window is not None

    rewritten = with_window(identity, window)

    identity_v2.validate(rewritten)
    assert identity_window(rewritten) == window
