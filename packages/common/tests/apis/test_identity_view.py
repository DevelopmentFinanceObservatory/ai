"""`common.apis.identity_view` against dfo-apis: each version 2 contract vector, and each
further definition `testkit.identity_v2` pairs, reads as the engine form dfo-apis'
`engine_definition` expands it to."""

from __future__ import annotations

import pytest
from common.apis.identity_view import dataset_view, engine_view, identity_window, with_window
from testkit import identity_v2


@pytest.mark.parametrize("name", identity_v2.engine_names())
def test_a_version_2_definition_reads_as_dfo_apis_expands_it(name: str) -> None:
    definition = identity_v2.engine_definition_of(name)
    identity_v2.validate(definition)

    assert engine_view(definition) == identity_v2.engine_form(name)


def test_every_definition_vector_has_its_engine_form() -> None:
    definitions = {
        name for name in identity_v2.vector_names() if "steps" not in identity_v2.vector(name)
    }

    assert definitions <= set(identity_v2.engine_names())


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


def test_an_open_role_of_another_type_is_left_out_of_the_view() -> None:
    identity = {**identity_v2.vector("open-party-default"), "open_roles": [{}, ["x"], "recipient"]}

    assert engine_view(identity)["open_roles"] == ["destination"]


def test_a_dataset_view_keeps_a_version_1_identity_as_stated_and_states_version_2_as_it() -> None:
    v1 = {**identity_v2.engine_form("open-party-kept"), "identity_version": "spec1"}

    assert dataset_view(v1) == {k: v for k, v in v1.items() if k != "requested_window"}
    assert dataset_view(identity_v2.vector("open-party-kept")) == dataset_view(v1)
