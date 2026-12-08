import pytest
from common.mcp.echoed_text import MAX_LABEL_CHARS, quoted_value


@pytest.mark.parametrize(
    ("value", "said"),
    [
        ("Kenya", '"Kenya"'),
        ('a"b', '"a\\"b"'),
        ("a\\b", '"a\\\\b"'),
        ("a\nb", '"a\\u000ab"'),
        ("y" * 300, f'"{"y" * MAX_LABEL_CHARS}...(truncated)"'),
    ],
)
def test_a_quoted_value_cannot_close_its_own_quotation(value: str, said: str) -> None:
    """A quote or backslash inside is escaped, a control character too, and a long
    value is capped inside the quotes."""
    assert quoted_value(value) == said


def test_text_quoted_whole_is_escaped_and_not_capped() -> None:
    """A user's question in a record is quoted whole, still escaped."""
    assert quoted_value('y"' * 300, cap=False) == '"' + 'y\\"' * 300 + '"'
