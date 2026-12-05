"""`common.materialisation.holder`: confirms it wires `Holder[MaterialisationStore]`
correctly -- not a re-test of `Holder` itself (see `test_holder.py` for that)."""

from __future__ import annotations

import logging

import pytest
from common.materialisation.stores.holder import aclose_store, get_store, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore


async def test_get_store_with_nothing_set_lazily_builds_an_in_memory_store() -> None:
    store = get_store()

    assert isinstance(store, InMemoryMaterialisationStore)
    assert get_store() is store


async def test_set_store_then_get_store_returns_the_set_store() -> None:
    fake = InMemoryMaterialisationStore()

    set_store(fake)

    assert get_store() is fake


async def test_aclose_store_closes_the_set_store_and_clears_the_holder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = InMemoryMaterialisationStore()
    set_store(fake)

    with caplog.at_level(logging.INFO, logger="common.materialisation.stores.holder"):
        await aclose_store()

    assert [
        (entry.levelno, entry.args)
        for entry in caplog.records
        if entry.name == "common.materialisation.stores.holder"
    ] == [(logging.INFO, ("InMemoryMaterialisationStore",))]

    rebuilt = get_store()
    assert rebuilt is not fake
    assert isinstance(rebuilt, InMemoryMaterialisationStore)


async def test_aclose_store_twice_in_a_row_is_a_no_op(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="common.materialisation.stores.holder"):
        await aclose_store()
        await aclose_store()

    assert not [
        entry for entry in caplog.records if entry.name == "common.materialisation.stores.holder"
    ]
