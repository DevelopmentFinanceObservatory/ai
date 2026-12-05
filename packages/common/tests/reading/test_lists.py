import pytest
from common.reading.lists import joined


@pytest.mark.parametrize(
    ("items", "conjunction", "oxford", "expected"),
    [
        ([], "and", True, ""),
        (["a"], "and", True, "a"),
        (["a", "b"], "and", True, "a and b"),
        (["a", "b", "c"], "and", True, "a, b, and c"),
        ([], "and", False, ""),
        (["a"], "and", False, "a"),
        (["a", "b"], "and", False, "a and b"),
        (["a", "b", "c"], "and", False, "a, b and c"),
        ([], "or", True, ""),
        (["a"], "or", True, "a"),
        (["a", "b"], "or", True, "a or b"),
        (["a", "b", "c"], "or", True, "a, b, or c"),
        ([], "or", False, ""),
        (["a"], "or", False, "a"),
        (["a", "b"], "or", False, "a or b"),
        (["a", "b", "c"], "or", False, "a, b or c"),
    ],
)
def test_joined(items, conjunction, oxford, expected):
    assert joined(items, conjunction=conjunction, oxford=oxford) == expected
