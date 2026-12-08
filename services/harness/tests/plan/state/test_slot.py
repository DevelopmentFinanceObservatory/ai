"""`harness.plan.state.slot`: what each load makes of a stored value, and what a
write stores."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import pytest
from harness.plan.state.slot import Slot, tuple_of_list, valid_entries, view_of, view_of_dict
from pydantic import BaseModel


@pytest.mark.parametrize(
    ("load", "stored", "read"),
    [
        (view_of_dict, None, MappingProxyType({})),
        (view_of_dict, 5, 5),
        (view_of_dict, "x", "x"),
        (view_of_dict, [1], [1]),
        (tuple_of_list, None, ()),
        (tuple_of_list, ["a", "b"], ("a", "b")),
        (tuple_of_list, 5, 5),
        (tuple_of_list, "ab", "ab"),
        (tuple_of_list, {"a": 1}, {"a": 1}),
    ],
    ids=[
        "view-unset",
        "view-number",
        "view-string",
        "view-list",
        "tuple-unset",
        "tuple-list",
        "tuple-number",
        "tuple-string",
        "tuple-dict",
    ],
)
def test_a_value_of_another_type_reads_as_or_reads_it(
    load: Callable[[Any], Any], stored: Any, read: Any
) -> None:
    """`view_of_dict` and `tuple_of_list` read every stored value as
    `stored or {}` and `stored or ()` do, but a dict as a view and a list as a
    tuple, where `view_of` and `tuple_of` raise on a number or wrap a string."""
    got = load(stored)

    assert (got, type(got)) == (read, type(read))


@pytest.mark.parametrize("load", [view_of, view_of_dict], ids=["view_of", "view_of_dict"])
def test_a_stored_dict_reads_as_a_view_that_refuses_assignment(
    load: Callable[[Any], Any],
) -> None:
    stored = {"a": 1}

    view = load(stored)

    assert view == stored
    with pytest.raises(TypeError):
        view["b"] = 2


_HELD = {"a": 1}
_LIST = ["a"]


@pytest.mark.parametrize(
    ("written", "stored"),
    [
        (view_of(_HELD), _HELD),
        (view_of_dict(_HELD), _HELD),
        (_HELD, _HELD),
        (_LIST, _LIST),
        (None, None),
    ],
    ids=["view_of-view", "view_of_dict-view", "dict", "list", "none"],
)
def test_a_write_stores_a_view_as_a_dict_and_any_other_value_as_it_is(
    written: Any, stored: Any
) -> None:
    """A slot's default dump stores a read-only view, such as a read of the
    slot itself, as a dict that JSON takes, and any other value as the same
    object."""
    state: dict[str, Any] = {}

    Slot("k").write(state, written)

    assert type(state["k"]) is type(stored)
    assert json.dumps(state["k"]) == json.dumps(stored)
    if not isinstance(written, MappingProxyType):
        assert state["k"] is written


class _Entry(BaseModel):
    spec_id: str


@pytest.mark.parametrize(
    ("stored", "held", "left_out"),
    [
        (None, [], 0),
        ([{"spec_id": "a"}, {"spec": "b"}, {"spec_id": "c"}], ["a", "c"], 1),
    ],
    ids=["unset", "one-refused"],
)
def test_valid_entries_leaves_out_and_logs_each_entry_the_model_refuses(
    stored: Any, held: list[str], left_out: int, caplog: pytest.LogCaptureFixture
) -> None:
    logger = logging.getLogger("tests.slot")

    with caplog.at_level(logging.WARNING, logger="tests.slot"):
        got = valid_entries(stored, _Entry, logger=logger, state_key="planner:entries")

    assert [entry.spec_id for entry in got] == held
    logged = [("tests.slot", ("planner:entries", left_out))] if left_out else []
    assert [
        (record.name, record.args[:2] if isinstance(record.args, tuple) else record.args)
        for record in caplog.records
    ] == logged
