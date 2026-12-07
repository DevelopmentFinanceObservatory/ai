"""`harness.plan.state.slot`: what each load makes of a stored value."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import pytest
from harness.plan.state.slot import tuple_of_list, view_of, view_of_dict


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
