import pytest
from common.mcp.echoed_text import (
    MAX_LABEL_CHARS,
    escape_control_chars,
    quoted_value,
    truncate_value,
)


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


def test_escape_control_chars_escapes_only_cc_and_cf_categories() -> None:
    assert escape_control_chars("a\nb\tc") == "a\\u000ab\\u0009c"
    # U+200B ZERO WIDTH SPACE is category Cf.
    assert escape_control_chars("a" + chr(0x200B) + "b") == "a\\u200bb"
    # Ordinary non-ASCII letters (category Ll here) pass through unchanged.
    assert escape_control_chars("café") == "café"
    assert escape_control_chars("plain text") == "plain text"


def test_truncate_value_escapes_before_measuring_the_length_cap() -> None:
    """A 200-character value made entirely of control characters escapes to
    1,200 characters -- if the cap were measured before escaping, that
    whole 1,200-character string would render. Escaping first means the cap is
    measured against (and applied to) the already-escaped string."""
    crafted = "\n" * 200
    result = truncate_value(crafted)
    assert len(result) == 200 + len("...(truncated)")
    assert "\n" not in result
    assert result.startswith("\\u000a\\u000a")
    assert result.endswith("...(truncated)")
