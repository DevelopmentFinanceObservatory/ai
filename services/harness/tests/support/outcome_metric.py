from __future__ import annotations

from collections.abc import Mapping, Sequence

# The compiler orders sources canonically, so a case does not state their order.
_UNORDERED_KEYS = frozenset({"sources"})


def matches_subset(expected: object, actual: object) -> bool:
    """Whether `actual` agrees with `expected` on every key or item `expected` names.

    Keys `expected` leaves out are not compared. A list must have the same length and order, since
    the tool sequence is under test, except under a key in `_UNORDERED_KEYS`.
    """
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return False
        actual_by_key = dict(actual)
        return all(
            key in actual_by_key and _matches_value(key, value, actual_by_key[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(matches_subset(e, a) for e, a in zip(expected, actual, strict=True))
        )
    return expected == actual


def _matches_value(key: object, expected: object, actual: object) -> bool:
    if key in _UNORDERED_KEYS and isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and _matches_unordered(expected, actual)
    return matches_subset(expected, actual)


def _matches_unordered(expected: Sequence[object], actual: Sequence[object]) -> bool:
    """Whether each item of `expected` matches a distinct item of `actual`, in any order. It
    backtracks, so a loose expectation that fits several items still finds an assignment.
    """
    if not expected:
        return True
    first, rest = expected[0], expected[1:]
    return any(
        matches_subset(first, candidate)
        and _matches_unordered(rest, [*actual[:index], *actual[index + 1 :]])
        for index, candidate in enumerate(actual)
    )
